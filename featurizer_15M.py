#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Featurizer para dataset de poker (BB-aware) — alta calidad y robusto.

- Lee una lista de ficheros parquet (parts.txt).
- 1ª pasada: computa medias/std de features numéricas (Welford), cuenta clases.
- 2ª pasada: convierte cada fila en tensores numpy y escribe shards .npz
  de train/val/test con splits determinísticos por semilla.
- Guarda un featurizer_metadata.json con:
    * mappings (phase2idx, action_classes, action2idx, action_space2idx)
    * pad_idx, vocab_size_cartas
    * numeric_keys + medias/stds
    * stack_bucket (short/medium/deep/auto) y bb_range si se infiere
    * raise_bins usados
    * totales y conteo de shards

CLI:
  python featurizer_15M.py \
      --parts data/short_15M.parts.txt \
      --out data/featurized_short \
      --seed 2718 \
      --stack-bucket auto \
      --shard-size 125000

Requisitos: pandas, numpy, pyarrow
"""
import os
import re
import gc
import json
import math
import time
import argparse
from datetime import datetime
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **kw: x  # fallback silencioso

# -----------------------
# Cartas y codificación
# -----------------------
RANKS = "23456789TJQKA"
SUITS = "cdhs"  # clubs, diamonds, hearts, spades
CARD2IDX = {r+s: i for i, (r, s) in enumerate((r, s) for r in RANKS for s in SUITS)}
IDX2CARD = {i: c for c, i in CARD2IDX.items()}
PAD_IDX = 52  # padding para board

# -----------------------
# Mapeos de fase y acciones
# (Mantenemos el orden observado en tus metadatos previos
#  para máxima compatibilidad)
# -----------------------
PHASE2IDX = {
    "flop": 0,
    "preflop": 1,
    "river": 2,
    "turn": 3,
}
# Acciones multicase con raises discretizados
ACTION_CLASSES = ["fold", "call", "raise_small", "raise_med", "raise_big", "allin"]
ACTION2IDX = {a: i for i, a in enumerate(ACTION_CLASSES)}
ACTION_SPACE2IDX = {"full": 0}

# -----------------------
# Features numéricas
# (mantenemos las 6 que ya usabas para evitar romper modelos)
# -----------------------
NUMERIC_KEYS = [
    "hero_stack_log",   # log1p(stack_bb)
    "pot_frac",         # pot_bb / (hero_stack_bb + pot_bb + eps)
    "to_call_frac",     # to_call_bb / (pot_bb + eps)   (puede >1 si to_call>pot)
    "raise_amount_frac",# raise_amount / max_possible_raise (si no aplica -> 0)
    "sims_used",        # sims usadas por acción (constante por dataset)
    "action_size_frac", # fracción target para raises (si no aplica -> 0)
]

# Umbrales para discretizar raise_small/med/big a partir de action_size_frac
DEFAULT_RAISE_BINS = (0.33, 0.66)  # (small<=0.33, med<=0.66, si no -> big)


def _infer_stack_bucket(parts_path: str) -> Tuple[str, Tuple[int, int] or None]:
    """
    Intenta inferir short/medium/deep a partir de la ruta del .parts.txt o de los filenames.
    """
    fname = os.path.basename(parts_path).lower()
    txt = open(parts_path, "r", encoding="utf-8").read().lower()
    if "short" in fname or "short" in txt:
        return "short", (1, 20)
    if "medium" in fname or "medium" in txt:
        return "medium", (21, 80)
    if "deep" in fname or "deep" in txt:
        return "deep", (81, 200)
    return "auto", None


def _safe_list_from_cell(x):
    """
    Convierte una celda que puede venir como:
      - lista python ['Kh','5h']
      - string 'Kh 5h' o 'Kh,5h'
      - json '["Kh","5h"]'
      - enteros 0..51 o strings 'Kh'
    a una lista de strings 'Kh','5h' (o ints 0..51), lo más robusto posible.
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    s = str(x).strip()
    if s == "":
        return []
    # JSON-like lista
    if s.startswith("[") and s.endswith("]"):
        try:
            val = json.loads(s)
            if isinstance(val, list):
                return val
        except Exception:
            pass
    # Separadores
    if " " in s or "," in s or ";" in s:
        parts = re.split(r"[,\s;]+", s)
        parts = [p for p in parts if p]
        return parts
    # Una sola carta?
    return [s]


def _card_to_idx(c) -> int:
    """
    Acepta:
      - 'Kh', 'Td'
      - entero 0..51
    Devuelve índice 0..51 (52 es padding).
    """
    if isinstance(c, (int, np.integer)):
        v = int(c)
        if 0 <= v <= 51:
            return v
        raise ValueError(f"Carta entera fuera de rango: {c}")
    s = str(c).strip().lower()
    if len(s) == 2 and s[0].upper() in RANKS and s[1] in SUITS:
        return CARD2IDX[s[0].upper()+s[1]]
    # Acepta '10h'
    if s.startswith("10") and len(s) == 3 and s[2] in SUITS:
        return CARD2IDX["T"+s[2]]
    raise ValueError(f"Carta no reconocida: {c}")


def _parse_hole(cell) -> Tuple[int, int]:
    arr = _safe_list_from_cell(cell)
    if len(arr) < 2:
        return (0, 1)  # valor dummy pero válido
    try:
        c0 = _card_to_idx(arr[0])
        c1 = _card_to_idx(arr[1])
    except Exception:
        # Reintento si venían como ints en str
        try:
            c0 = int(arr[0]); c1 = int(arr[1])
            c0 = c0 if 0 <= c0 <= 51 else 0
            c1 = c1 if 0 <= c1 <= 51 else 1
        except Exception:
            c0, c1 = 0, 1
    return (c0, c1)


def _parse_board(cell) -> List[int]:
    arr = _safe_list_from_cell(cell)
    out = []
    for i in range(min(5, len(arr))):
        try:
            out.append(_card_to_idx(arr[i]))
        except Exception:
            out.append(PAD_IDX)  # si no parsea, pad
    while len(out) < 5:
        out.append(PAD_IDX)
    return out


def _phase_to_idx(p: Any) -> int:
    s = str(p).strip().lower()
    return PHASE2IDX.get(s, PHASE2IDX["preflop"])


def _discretize_raise(asf: float, bins: Tuple[float, float]) -> int:
    """
    asf: action_size_frac en [0,1] (idealmente).
    bins: (b1, b2) -> small<=b1, med<=b2, sino big
    """
    if asf is None or (isinstance(asf, float) and math.isnan(asf)):
        return ACTION2IDX["raise_med"]
    try:
        x = float(asf)
    except Exception:
        return ACTION2IDX["raise_med"]
    if x <= bins[0]:
        return ACTION2IDX["raise_small"]
    if x <= bins[1]:
        return ACTION2IDX["raise_med"]
    return ACTION2IDX["raise_big"]


def _label_from_row(row: pd.Series, bins: Tuple[float, float]) -> int:
    at = str(row.get("action_type", "call")).strip().lower()
    if at == "fold":
        return ACTION2IDX["fold"]
    if at == "call":
        return ACTION2IDX["call"]
    if at == "allin":
        return ACTION2IDX["allin"]
    # raise genérico
    return _discretize_raise(row.get("action_size_frac", np.nan), bins)


def _compute_numeric_row(row: pd.Series) -> Dict[str, float]:
    """
    Calcula las 6 features con unidades en BB.
    Si faltan columnas, robustece imputando 0 salvo sims_used.
    """
    hero_stack = float(row.get("hero_stack", 0.0))  # en BB (el generador ya emite BB)
    pot = float(row.get("pot", 0.0))               # en BB
    to_call = float(row.get("to_call", 0.0))       # en BB
    raise_amt = float(row.get("raise_amount", 0.0))# en BB
    sims_used = float(row.get("sims_used", 0.0))
    asf = row.get("action_size_frac", 0.0)
    try:
        asf = float(asf)
    except Exception:
        asf = 0.0

    eps = 1e-9
    hero_stack_log = math.log1p(max(hero_stack, 0.0))
    pot_frac = pot / max(hero_stack + pot + eps, eps)
    to_call_frac = to_call / max(pot + eps, eps)
    # Normalizamos raise_amount por stack+pot para que quede en [0,1] approx
    denom = max(hero_stack + pot + eps, eps)
    raise_amount_frac = min(max(raise_amt / denom, 0.0), 1.0)

    return {
        "hero_stack_log": hero_stack_log,
        "pot_frac": pot_frac,
        "to_call_frac": to_call_frac,
        "raise_amount_frac": raise_amount_frac,
        "sims_used": sims_used,
        "action_size_frac": asf if 0.0 <= asf <= 1.0 else 0.0,
    }


class OnlineStats:
    """ Welford online mean/std por clave. """
    def __init__(self, keys: List[str]):
        self.keys = keys
        self.count = 0
        self.mean = {k: 0.0 for k in keys}
        self.M2 = {k: 0.0 for k in keys}

    def update(self, row_vals: Dict[str, float]):
        self.count += 1
        for k in self.keys:
            x = float(row_vals.get(k, 0.0))
            delta = x - self.mean[k]
            self.mean[k] += delta / self.count
            delta2 = x - self.mean[k]
            self.M2[k] += delta * delta2

    def finalize(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        if self.count < 2:
            return self.mean, {k: 1.0 for k in self.keys}
        var = {k: (self.M2[k] / (self.count - 1)) for k in self.keys}
        std = {k: math.sqrt(max(var[k], 1e-12)) for k in self.keys}
        return self.mean, std


def _read_parts(parts_path: str) -> List[str]:
    with open(parts_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    # Admite rutas relativas
    base = os.path.dirname(os.path.abspath(parts_path))
    out = []
    for ln in lines:
        if os.path.isabs(ln):
            out.append(ln)
        else:
            out.append(os.path.normpath(os.path.join(base, ln)))
    return out


def _det_split_mask(n: int, seed: int, ratios=(0.8, 0.1, 0.1)):
    """ Devuelve indices de split determinísticos con RNG semillado. """
    assert abs(sum(ratios) - 1.0) < 1e-6
    rng = np.random.RandomState(seed)
    r = rng.rand(n)
    bounds = (ratios[0], ratios[0] + ratios[1])
    # 0->train, 1->val, 2->test
    mask = np.zeros(n, dtype=np.int8)
    mask[r >= bounds[1]] = 2
    mask[(r >= bounds[0]) & (r < bounds[1])] = 1
    return mask


def _standardize(x: np.ndarray, mean: float, std: float):
    if std <= 1e-12:
        return x - mean
    return (x - mean) / std


def first_pass(parts: List[str],
               raise_bins: Tuple[float, float]) -> Dict[str, Any]:
    """
    Recorre todos los parquet y acumula estadísticas numéricas + dist. acciones.
    """
    stats = OnlineStats(NUMERIC_KEYS)
    action_counts = {a: 0 for a in ACTION_CLASSES}
    total_rows = 0

    for fp in tqdm(parts, desc="Primera pasada (stats)"):
        df = pd.read_parquet(fp, engine="pyarrow")
        # columnas mínimas
        need_cols = ["hero_stack", "pot", "to_call", "raise_amount",
                     "sims_used", "action_size_frac", "action_type"]
        miss = [c for c in need_cols if c not in df.columns]
        for c in miss:
            df[c] = 0.0

        for _, row in df.iterrows():
            nr = _compute_numeric_row(row)
            stats.update(nr)
            total_rows += 1
            # clase
            cls = ACTION_CLASSES[_label_from_row(row, raise_bins)]
            action_counts[cls] += 1

        del df
        gc.collect()

    means, stds = stats.finalize()
    return {
        "total_rows": total_rows,
        "numeric_means": means,
        "numeric_stds": stds,
        "action_counts": action_counts,
    }


def second_pass(parts: List[str],
                out_dir: str,
                seed: int,
                numeric_means: Dict[str, float],
                numeric_stds: Dict[str, float],
                raise_bins: Tuple[float, float],
                shard_size: int = 125000,
                split_ratios=(0.8, 0.1, 0.1)) -> Dict[str, Any]:
    """
    Convierte a shards .npz (train/val/test). Devuelve resumen.
    """
    # Buffers
    buf = {
        0: {"hole": [], "board": [], "phase": [], "n_players": [],
            "numeric": [], "action": [], "value": []},  # train
        1: {"hole": [], "board": [], "phase": [], "n_players": [],
            "numeric": [], "action": [], "value": []},  # val
        2: {"hole": [], "board": [], "phase": [], "n_players": [],
            "numeric": [], "action": [], "value": []},  # test
    }
    shard_idx = {0: 0, 1: 0, 2: 0}
    shard_counts = {0: 0, 1: 0, 2: 0}
    processed = 0

    def flush(split_id: int):
        nonlocal shard_idx
        data = buf[split_id]
        if not data["hole"]:
            return
        out_sub = {0: "train", 1: "val", 2: "test"}[split_id]
        subdir = os.path.join(out_dir, out_sub)
        os.makedirs(subdir, exist_ok=True)
        fn = os.path.join(subdir, f"shard_{shard_idx[split_id]:05d}.npz")
        # Convertir a arrays compactos
        npz = {
            "hole": np.array(data["hole"], dtype=np.int16),
            "board": np.array(data["board"], dtype=np.int16),
            "phase": np.array(data["phase"], dtype=np.int8),
            "n_players": np.array(data["n_players"], dtype=np.int8),
            "numeric": np.array(data["numeric"], dtype=np.float32),
            "action": np.array(data["action"], dtype=np.int8),
            "value": np.array(data["value"], dtype=np.float32),
        }
        np.savez_compressed(fn, **npz)
        shard_idx[split_id] += 1
        shard_counts[split_id] += len(npz["action"])
        # reset
        for k in data:
            data[k].clear()

    # 2ª pasada
    file_seed = seed
    for fp in tqdm(parts, desc="Segunda pasada (featurize)"):
        df = pd.read_parquet(fp, engine="pyarrow")

        # Mínimos y compatibilidad de nombres
        # cartas
        hole_col = "hero_hole" if "hero_hole" in df.columns else ("hole" if "hole" in df.columns else None)
        board_col = "board" if "board" in df.columns else None
        if hole_col is None:
            # Muchas pipelines usan 'hole_cards'
            hole_col = "hole_cards" if "hole_cards" in df.columns else None
        if hole_col is None:
            raise RuntimeError(f"No encuentro columna de hole cards en {fp}")

        # fase, jugadores
        phase_col = "phase" if "phase" in df.columns else ("street" if "street" in df.columns else None)
        if phase_col is None:
            raise RuntimeError(f"No encuentro columna 'phase'/'street' en {fp}")
        npl_col = "n_players" if "n_players" in df.columns else ("players" if "players" in df.columns else None)
        if npl_col is None:
            npl_col = "num_players" if "num_players" in df.columns else None
        if npl_col is None:
            raise RuntimeError(f"No encuentro columna n_players en {fp}")

        # valor target
        value_col = None
        for cand in ["ev", "value", "target_value", "q_value"]:
            if cand in df.columns:
                value_col = cand
                break
        if value_col is None:
            # si no hay, 0
            df["ev"] = 0.0
            value_col = "ev"

        # llenar ausentes de numéricas
        num_fill = {
            "hero_stack": 0.0, "pot": 0.0, "to_call": 0.0,
            "raise_amount": 0.0, "sims_used": 0.0, "action_size_frac": 0.0
        }
        for k, v in num_fill.items():
            if k not in df.columns:
                df[k] = v

        # Split determinístico por fila
        n = len(df)
        split_mask = _det_split_mask(n, file_seed, split_ratios)
        file_seed += 1  # distinta semilla por archivo para mejor aleatoriedad reproducible

        # Parse fila a fila (robusto, pero más lento; preferimos calidad a velocidad)
        for i, row in df.iterrows():
            # cartas
            h0, h1 = _parse_hole(row[hole_col])
            bd = _parse_board(row[board_col]) if board_col and (row.get(board_col, None) is not None) else [PAD_IDX]*5
            phase = _phase_to_idx(row[phase_col])
            n_players = int(row[npl_col]) if not pd.isna(row[npl_col]) else 6

            # numéricas
            nrow = _compute_numeric_row(row)
            # estandarizar
            vec = []
            for k in NUMERIC_KEYS:
                vec.append(_standardize(nrow[k], numeric_means[k], numeric_stds[k]))

            # label
            y = _label_from_row(row, raise_bins)
            val = float(row[value_col]) if not pd.isna(row[value_col]) else 0.0

            split_id = int(split_mask[i % n])  # i es index, por si no es 0..n-1
            b = buf[split_id]
            b["hole"].append([h0, h1])
            b["board"].append(bd)
            b["phase"].append(phase)
            b["n_players"].append(n_players)
            b["numeric"].append(vec)
            b["action"].append(y)
            b["value"].append(val)
            processed += 1

            # flush si toca
            if len(b["action"]) >= shard_size:
                flush(split_id)

        del df
        gc.collect()

    # flush remanente
    for sid in (0, 1, 2):
        flush(sid)

    return {
        "processed_rows": processed,
        "shard_counts": {
            "train": int(shard_counts[0]),
            "val": int(shard_counts[1]),
            "test": int(shard_counts[2]),
        }
    }


def main():
    ap = argparse.ArgumentParser(description="Featurizer BB-aware (alta calidad)")
    ap.add_argument("--parts", type=str, required=True,
                    help="Ruta al .parts.txt (uno por línea con path a .parquet)")
    ap.add_argument("--out", type=str, required=True, help="Directorio de salida")
    ap.add_argument("--seed", type=int, default=2718)
    ap.add_argument("--stack-bucket", type=str, default="auto",
                    choices=["short", "medium", "deep", "auto"],
                    help="Etiqueta del rango de BB para metadatos. 'auto' intenta inferirlo.")
    ap.add_argument("--raise-bins", type=str, default="0.33,0.66",
                    help="Umbrales para raise_small/med/big. Ej: '0.3,0.7'")
    ap.add_argument("--shard-size", type=int, default=125000,
                    help="Ejemplos por shard .npz antes de volcar a disco")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    parts = _read_parts(args.parts)
    stack_bucket, bb_range = (args.stack_bucket, None)
    if args.stack_bucket == "auto":
        stack_bucket, bb_range = _infer_stack_bucket(args.parts)

    # raise bins
    try:
        b1, b2 = [float(x) for x in args.raise_bins.split(",")]
    except Exception:
        b1, b2 = DEFAULT_RAISE_BINS
    raise_bins = (min(max(b1, 0.0), 0.99), min(max(b2, 0.0), 0.999))
    if raise_bins[1] < raise_bins[0]:
        raise_bins = DEFAULT_RAISE_BINS

    t0 = time.time()
    fp_stats = first_pass(parts, raise_bins)
    t1 = time.time()
    sp_stats = second_pass(parts,
                           out_dir=args.out,
                           seed=args.seed,
                           numeric_means=fp_stats["numeric_means"],
                           numeric_stds=fp_stats["numeric_stds"],
                           raise_bins=raise_bins,
                           shard_size=args.shard_size)
    t2 = time.time()

    # Metadatos
    meta = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "pad_idx": PAD_IDX,
        "vocab_size_cards": 53,
        "phase2idx": PHASE2IDX,
        "action_space2idx": ACTION_SPACE2IDX,
        "action_classes": ACTION_CLASSES,
        "action2idx": ACTION2IDX,
        "numeric_keys": NUMERIC_KEYS,
        "numeric_means": fp_stats["numeric_means"],
        "numeric_stds": fp_stats["numeric_stds"],
        "total_processed": sp_stats["processed_rows"],
        "shard_counts": sp_stats["shard_counts"],
        "action_counts_first_pass": fp_stats["action_counts"],
        "stack_bucket": stack_bucket,
        "bb_range": bb_range,
        "raise_bins": {"small": raise_bins[0], "med": raise_bins[1]},
        "timings_sec": {"first_pass": t1 - t0, "second_pass": t2 - t1, "total": t2 - t0},
    }
    with open(os.path.join(args.out, "featurizer_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Resumen legible
    print("\nFeaturization finished. Summary:")
    print(json.dumps({
        "processed_rows": sp_stats["processed_rows"],
        "shard_counts": sp_stats["shard_counts"],
        "split_counts": sp_stats["shard_counts"],
        "stack_bucket": stack_bucket,
        "bb_range": bb_range,
        "raise_bins": raise_bins,
        "numeric_means": fp_stats["numeric_means"],
        "numeric_stds": fp_stats["numeric_stds"],
        "action_counts": fp_stats["action_counts"],
        "timings_sec": meta["timings_sec"],
    }, indent=2))

if __name__ == "__main__":
    main()
