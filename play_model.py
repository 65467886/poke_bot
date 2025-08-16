#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
play_model.py — Modo online/interactivo para el modelo Policy+Value (corregido)
================================================================================

- Carga un checkpoint entrenado.
- Reconstruye las dimensiones con eval_model.load_model (o adapta si hace falta).
- Usa featurizer_metadata.json para:
  - action_classes (orden de la política)
  - phase2idx
  - numeric_means/stds para normalizar (MISMO ORDEN QUE EN EL FEATURIZADOR)
- Bucle interactivo: introduces estado de la mano, devuelve acción sugerida y valor.

Ejemplo:
python play_model.py --checkpoint runs/sup_policy_value/checkpoint_best.pt \
                     --metadata data/featurized/featurizer_metadata.json \
                     --device cuda
"""

from __future__ import annotations
import argparse
import json
import math
import re
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F

# Usar los parsers del featurizador para garantizar el MISMO mapeo 0..51
from featurizer_15M import parse_hole as fe_parse_hole, parse_board as fe_parse_board
from featurizer_15M import parse_card_item as fe_parse_card_item, PAD_IDX as FE_PAD_IDX

# Cargador del modelo (tu eval_model.py)
from eval_model import load_model


# ---------------------------
# Parsers robustos (envoltorios)
# ---------------------------

def parse_hole_cards(text: str) -> Tuple[int, int]:
    """
    Acepta "Kh 5h" o "Kh,5h" o "['Kh','5h']" y devuelve (i0, i1) 0..51 o PAD si falta.
    """
    s = (text or "").strip()
    if not s:
        return fe_parse_hole(None)
    # normalizar separadores
    if ',' not in s and ' ' in s:
        s = ','.join(re.split(r'\s+', s.strip()))
    try:
        return fe_parse_hole(s)
    except Exception:
        # fallback: tokens manuales
        toks = [t for t in re.split(r'[,\s]+', s) if t]
        vals = []
        for t in toks[:2]:
            ci = fe_parse_card_item(t)
            vals.append(FE_PAD_IDX if ci is None else int(ci))
        while len(vals) < 2:
            vals.append(FE_PAD_IDX)
        return (vals[0], vals[1])

def parse_board_cards(text: str) -> List[int]:
    """
    Acepta "3d 4h 8h As" o "3d,4h,8h,As" o "['3d','4h',...]" y devuelve 5 ints (pad a 5).
    """
    s = (text or "").strip()
    if not s:
        return fe_parse_board(None)
    # normalizar separadores
    if ',' not in s and ' ' in s:
        s = ','.join(re.split(r'\s+', s.strip()))
    try:
        arr = fe_parse_board(s)
        # asegurar longitud 5
        arr = list(map(int, arr))
        while len(arr) < 5:
            arr.append(FE_PAD_IDX)
        return arr[:5]
    except Exception:
        # fallback manual
        toks = [t for t in re.split(r'[,\s]+', s) if t]
        out = []
        for t in toks[:5]:
            ci = fe_parse_card_item(t)
            out.append(FE_PAD_IDX if ci is None else int(ci))
        while len(out) < 5:
            out.append(FE_PAD_IDX)
        return out[:5]


# ---------------------------
# Numeric featurizer (online) consistente con el featurizador
# ---------------------------

NUMERIC_ORDER = ['hero_stack_log', 'pot_frac', 'to_call_frac', 'raise_amount_frac', 'sims_used']

class OnlineNumeric:
    def __init__(self, means: Dict[str, float], stds: Dict[str, float]) -> None:
        self.means = means
        self.stds = {k: (v if (v is not None and abs(v) > 1e-12) else 1.0) for k, v in stds.items()}

    @staticmethod
    def safe_log1p(x: float) -> float:
        try:
            return float(math.log1p(max(0.0, float(x))))
        except Exception:
            return 0.0

    def z(self, key: str, val: float) -> float:
        m = float(self.means.get(key, 0.0))
        s = float(self.stds.get(key, 1.0))
        return (float(val) - m) / (s if abs(s) > 0 else 1.0)

    def build(self, pot: float, to_call: float, stack: float,
              default_raise_frac: Optional[float] = None,
              default_sims: Optional[float] = None) -> np.ndarray:
        """
        Construye el vector z-score en el orden del featurizador:
        [hero_stack_log, pot_frac, to_call_frac, raise_amount_frac, sims_used]
        - Para raise_amount_frac y sims_used usa defaults si no se pasan (o la media del metadata).
        """
        pot = float(pot or 0.0)
        to_call = float(to_call or 0.0)
        stack = float(stack or 0.0)
        stack_safe = max(1e-9, stack)

        # features crudas
        hero_stack_log = self.safe_log1p(stack)
        pot_frac = pot / stack_safe
        to_call_frac = to_call / stack_safe
        raise_amount_frac = default_raise_frac
        if raise_amount_frac is None:
            raise_amount_frac = float(self.means.get('raise_amount_frac', 0.0))
        sims_used = default_sims
        if sims_used is None:
            sims_used = float(self.means.get('sims_used', 0.0))

        raw = {
            'hero_stack_log': hero_stack_log,
            'pot_frac': pot_frac,
            'to_call_frac': to_call_frac,
            'raise_amount_frac': raise_amount_frac,
            'sims_used': sims_used,
        }
        vec = [self.z(k, raw[k]) for k in NUMERIC_ORDER]
        return np.asarray(vec, dtype=np.float32)


# ---------------------------
# Utilidades
# ---------------------------

def infer_phase_from_board_len(board_str: str, fallback: str = 'preflop') -> str:
    s = (board_str or '').strip()
    if not s:
        return 'preflop'
    # contar tokens (admite espacios o comas)
    toks = [t for t in re.split(r'[,\s]+', s) if t]
    n = len(toks)
    if n == 0:
        return 'preflop'
    if n == 3:
        return 'flop'
    if n == 4:
        return 'turn'
    if n >= 5:
        return 'river'
    # (1 o 2 cartas sueltas) — cae a fallback
    return fallback

def phase_to_idx(name: str, phase2idx: Dict[str, int]) -> int:
    name = (name or '').strip().lower()
    # buscar exacto o por case-insensitive
    if name in phase2idx:
        return int(phase2idx[name])
    for k, v in phase2idx.items():
        if k.lower() == name:
            return int(v)
    # último recurso: si no existe, intenta predefinidos
    alias = {'pre': 'preflop', 'pf': 'preflop'}
    name2 = alias.get(name, name)
    if name2 in phase2idx:
        return int(phase2idx[name2])
    raise KeyError(f"Fase '{name}' no encontrada en phase2idx={phase2idx}")


# ---------------------------
# Main CLI
# ---------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--device", default="cpu")
    # Opcionales: si quieres sobreescribir los valores por defecto
    p.add_argument("--default-sims", type=float, default=None, help="Override de sims_used; por defecto usa el mean del metadata")
    p.add_argument("--assume-raise-frac", type=float, default=None, help="Override de raise_amount_frac; por defecto usa el mean del metadata")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or str(args.device).lower() == 'cpu' else 'cpu')

    # --- Cargar metadata ---
    with open(args.metadata, "r") as f:
        meta = json.load(f)

    # Elementos clave del metadata
    pad_idx = int(meta.get("pad_idx", FE_PAD_IDX))
    phase2idx = meta.get("phase2idx", {})
    action_classes = meta.get("action_classes", ["fold", "call", "raise_small", "raise_med", "raise_big", "allin"])

    # Means/stds (necesitamos al menos los 5 usados en entrenamiento)
    numeric_means = meta.get("numeric_means", {})
    numeric_stds = meta.get("numeric_stds", {})
    # Verificación suave de claves
    missing = [k for k in NUMERIC_ORDER if k not in numeric_means or k not in numeric_stds]
    if missing:
        print(f"[WARN] Faltan medias/stds en metadata para: {missing}. Se usarán 0/1 por defecto.")
        for k in missing:
            numeric_means.setdefault(k, 0.0)
            numeric_stds.setdefault(k, 1.0)
    num_actions = len(action_classes)
    numeric_dim = len(NUMERIC_ORDER)  # 5

    # --- Cargar modelo ---
    # Nota: load_model (tu eval_model.py) maneja inferencia de shapes del checkpoint; le pasamos numeric_dim y num_actions
    model = load_model(
        args.checkpoint, device, meta,
        numeric_dim=numeric_dim, num_actions=num_actions,
        card_emb_dim=meta.get("card_emb_dim", 48),
        phase_emb_dim=meta.get("phase_emb_dim", 8),
        player_emb_dim=meta.get("player_emb_dim", 8),
        hidden_sizes=meta.get("hidden_sizes", [512, 256]),
        dropout=meta.get("dropout", 0.1),
        model_module=meta.get("model_module", None)
    )
    model.eval()

    # Numeric featurizer
    numfe = OnlineNumeric(numeric_means, numeric_stds)

    idx2action = {i: a for i, a in enumerate(action_classes)}

    print("\nMODO ONLINE — listo.")
    print("(Consejo: escribe las cartas separadas por espacio o coma. Ej: 'Kh 5h', '3d 4h 8h As')\n")

    while True:
        try:
            hole_str = input("Tus cartas [q para salir]: ").strip()
        except EOFError:
            break
        if hole_str.lower() == "q":
            break
        board_str = input("Mesa: ").strip()

        # Valores numéricos del estado
        def _ask_float(prompt: str, default: Optional[float] = None) -> float:
            while True:
                raw = input(prompt + (f" [{default}]: " if default is not None else ": ")).strip()
                if not raw and default is not None:
                    return float(default)
                try:
                    return float(raw.replace(",", "."))
                except Exception:
                    print("Valor no válido, intenta de nuevo.")
        def _ask_int(prompt: str, default: Optional[int] = None, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
            while True:
                raw = input(prompt + (f" [{default}]: " if default is not None else ": ")).strip()
                if not raw and default is not None:
                    v = int(default)
                else:
                    try:
                        v = int(raw)
                    except Exception:
                        print("Valor no válido, intenta de nuevo.")
                        continue
                if lo is not None and v < lo:
                    print(f"Debe ser ≥ {lo}"); continue
                if hi is not None and v > hi:
                    print(f"Debe ser ≤ {hi}"); continue
                return v

        pot = _ask_float("Bote", 0.0)
        to_call = _ask_float("To call", 0.0)
        stack = _ask_float("Stack", 0.0)
        n_players = _ask_int("Jugadores", 6, lo=2, hi=9)

        # Fase inferida por nº de cartas del board
        phase_name = infer_phase_from_board_len(board_str, fallback='preflop')
        try:
            phase_idx = phase_to_idx(phase_name, phase2idx)
        except Exception:
            # Si no está mapeada, intenta fallback razonable
            if phase2idx:
                # coge el primero
                phase_idx = list(phase2idx.values())[0]
            else:
                phase_idx = 0

        # --- Codificación de inputs ---
        hole0, hole1 = parse_hole_cards(hole_str)
        board = parse_board_cards(board_str)
        # numeric vector (normalizado)
        numeric_vec = numfe.build(
            pot=pot, to_call=to_call, stack=stack,
            default_raise_frac=args.assume_raise_frac,
            default_sims=args.default_sims
        )

        # Tensores 1D donde corresponda (¡IMPORTANTE!: n_players como (B,), NO (B,1))
        hole_t = torch.tensor([[hole0, hole1]], dtype=torch.long, device=device)         # (1,2)
        board_t = torch.tensor([board], dtype=torch.long, device=device)                 # (1,5)
        numeric_t = torch.tensor([numeric_vec], dtype=torch.float32, device=device)      # (1,5)
        phase_t = torch.tensor([phase_idx], dtype=torch.long, device=device)             # (1,)
        npl_t = torch.tensor([n_players], dtype=torch.long, device=device)               # (1,)  <-- CORREGIDO

        with torch.no_grad():
            logits, value = model(hole_t, board_t, numeric_t, phase_t, npl_t)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            value = float(value.item())

        print("\nProbabilidades de acción:")
        for i in range(len(action_classes)):
            print(f"  {idx2action[i]}: {probs[i]:.3f}")

        best_idx = int(np.argmax(probs))
        print("\n=== SUGERENCIA DEL MODELO ===")
        print(f"Acción: {idx2action[best_idx]}")
        print(f"Valor esperado estimado: {value:.3f}")
        print("==============================\n")


if __name__ == "__main__":
    main()
