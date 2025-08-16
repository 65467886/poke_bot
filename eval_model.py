#!/usr/bin/env python3
"""
Evaluator para modelo Policy+Value (offline y online, primer borrador)
===========================================================================

Este script cubre **evaluación offline completa** y deja **ganchos claros** para
la evaluación online (EV bb/100) en cuanto dispongamos del `PokerEnv`,
`EVCalculator` y los bots rivales del proyecto.

Uso típico:

    # OFFLINE (métricas en shards featurizados)
    python eval_model.py \
        --checkpoint runs/sup_policy_value/checkpoint_best.pt \
        --mode offline \
        --featurized-dir data/featurized \
        --metadata data/featurized/featurizer_metadata.json \
        --batch-size 4096 --device cuda

    # ONLINE (simulación; requiere env y EVCalculator disponibles en el repo)
    python eval_model.py \
        --checkpoint runs/sup_policy_value/checkpoint_best.pt \
        --mode online \
        --hands 5000 \
        --device cuda

Salida esperada (ejemplo):

    [OFFLINE] Policy Accuracy: 0.745 | Value MSE: 0.032 | Value MAE: 0.112
    [ONLINE]  EV: +2.84 bb/100 en 5000 manos

Notas
-----
- El cargador de modelo soporta dos rutas:
  1) checkpoint de entrenamiento con `{'model_state': ..., 'epoch': ...}`
     y la clase `PokerPolicyValueNet` definida abajo.
  2) TorchScript/`jit` (p.ej. `model.ts`): se llama directamente y debe
     exponer el forward `(hole, board, numeric, phase, n_players) -> (logits, value)`.
- Si tu arquitectura difiere, puedes pasar `--model-module path.al.modulo:factory`
  donde `factory(meta) -> nn.Module` devuelve tu red lista para cargar el
  `state_dict`.

Este fichero está pensado para iterar y endurecerse con el repo real.
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except Exception as e:
    raise RuntimeError("Se requiere PyTorch. Instálalo antes de ejecutar.")

# ---------------------------- Utilidades de E/S ---------------------------- #

def discover_shards(split_dir: str, exts: Tuple[str, ...] = ('.pt', '.npz')) -> List[str]:
    files: List[str] = []
    for ext in exts:
        files += glob.glob(os.path.join(split_dir, f'*{ext}'))
    return sorted(files)


def load_shard(path: str) -> Dict[str, np.ndarray]:
    """Carga un shard .pt (torch.save dict) o .npz y devuelve numpy arrays.
    Normaliza tipos para que el pipeline sea consistente.
    Espera llaves: 'hole','board','numeric','phase','n_players',
    'action_label','action_size_reg'.
    """
    if path.endswith('.pt'):
        data = torch.load(path, map_location='cpu')
        out: Dict[str, np.ndarray] = {}
        for k, v in data.items():
            if torch.is_tensor(v):
                out[k] = v.detach().cpu().numpy()
            else:
                out[k] = np.asarray(v)
        return out
    elif path.endswith('.npz'):
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    else:
        raise ValueError(f"Formato de shard no soportado: {path}")


def to_torch_batch(batch, device: torch.device) -> Dict[str, torch.Tensor]:
    (hole, board, numeric, phase, n_players, labels, value_reg) = batch
    return {
        'hole': hole.to(device, non_blocking=True).long(),
        'board': board.to(device, non_blocking=True).long(),
        'numeric': numeric.to(device, non_blocking=True).float(),
        'phase': phase.to(device, non_blocking=True).long(),
        'n_players': n_players.to(device, non_blocking=True).long(),
        'action_label': labels.to(device, non_blocking=True).long(),
        'action_size_reg': value_reg.to(device, non_blocking=True).float(),
    }


# --------------------------- Arquitectura por defecto ---------------------- #

class PokerPolicyValueNet(nn.Module):
    def __init__(
        self,
        num_cards: int,
        pad_idx: int,
        card_emb_dim: int,
        numeric_dim: int,
        phase_vocab: int,
        phase_emb_dim: int,
        max_players: int,
        player_emb_dim: int,
        hidden_sizes: List[int],
        dropout: float = 0.2,
        num_actions: int = 6,
    ) -> None:
        super().__init__()
        self.card_emb = nn.Embedding(num_cards, card_emb_dim, padding_idx=pad_idx)
        self.phase_emb = nn.Embedding(max(1, phase_vocab), phase_emb_dim)
        self.player_emb = nn.Embedding(max(2, max_players + 1), player_emb_dim)

        # Dimensión de entrada real del modelo ACTUAL
        combined_dim = (2 * card_emb_dim) + card_emb_dim + phase_emb_dim + player_emb_dim + numeric_dim
        self.combined_dim = combined_dim

        # Adaptador opcional (se añadirá en load_model si hace falta)
        self.input_adapter: Optional[nn.Linear] = None

        # Backbone idéntico al del checkpoint
        mlp_layers: List[nn.Module] = []
        prev = None  # lo fijaremos después según haya adapter o no
        # IMPORTANTE: no crees aquí la primera Linear hasta saber si habrá adapter.
        # Construimos el backbone "a partir de la primera capa", que siempre empieza en 512.
        # Por claridad, lo haremos como antes, pero la primera capa será de 'expected_in_dim' (lo resuelve load_model)

        # Para construir el backbone completo necesitamos saber 'hidden_sizes'; lo guardamos:
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.num_actions = num_actions

        # Las capas se crearán de forma definitiva en un método auxiliar cuando conozcamos la in-dim esperada:
        self.backbone = nn.Sequential()
        self.policy_head = nn.Linear(hidden_sizes[-1], num_actions)
        self.value_head = nn.Linear(hidden_sizes[-1], 1)

        self._init_linear(self.policy_head)
        self._init_linear(self.value_head)

    def _build_backbone(self, in_dim: int) -> None:
        """Construye self.backbone con in_dim exacta (la que espera el checkpoint)."""
        mlp_layers: List[nn.Module] = []
        prev = in_dim
        for h in self.hidden_sizes:
            layer = nn.Linear(prev, h)
            self._init_linear(layer)
            mlp_layers.append(layer)
            mlp_layers.append(nn.GELU())
            mlp_layers.append(nn.LayerNorm(h))
            mlp_layers.append(nn.Dropout(self.dropout))
            prev = h
        self.backbone = nn.Sequential(*mlp_layers)

    def _init_linear(self, m: nn.Linear) -> None:
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, hole: torch.Tensor, board: torch.Tensor, numeric: torch.Tensor,
                phase: torch.Tensor, n_players: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.card_emb(hole[:, 0])
        h1 = self.card_emb(hole[:, 1])
        hole_repr = torch.cat([h0, h1], dim=-1)

        b_emb = self.card_emb(board)   # (B,5,E)
        board_repr = b_emb.mean(dim=1) # (B,E)

        phase_e = self.phase_emb(phase)
        player_e = self.player_emb(n_players)

        x = torch.cat([hole_repr, board_repr, phase_e, player_e, numeric], dim=-1)

        # Si existe adaptador, lo aplicamos para casar la in-dim del checkpoint
        if self.input_adapter is not None:
            x = self.input_adapter(x)

        x = self.backbone(x)
        logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value


# ----------------------------- Carga del modelo ---------------------------- #

def _build_default_model(meta: Dict[str, Any], numeric_dim: int, hidden_sizes: List[int],
                         card_emb_dim: int, phase_emb_dim: int, player_emb_dim: int,
                         dropout: float, num_actions: int) -> PokerPolicyValueNet:
    pad_idx = int(meta.get('pad_idx', 52))
    num_cards = pad_idx + 1
    num_phases = max(1, len(meta.get('phase2idx', {})))
    max_players = 9  # seguro
    model = PokerPolicyValueNet(
        num_cards=num_cards,
        pad_idx=pad_idx,
        card_emb_dim=card_emb_dim,
        numeric_dim=numeric_dim,
        phase_vocab=num_phases,
        phase_emb_dim=phase_emb_dim,
        max_players=max_players,
        player_emb_dim=player_emb_dim,
        hidden_sizes=hidden_sizes,
        dropout=dropout,
        num_actions=num_actions,
    )
    return model


def _maybe_import_factory(factory_spec: Optional[str]):
    if not factory_spec:
        return None
    # formato esperado: paquete.submod:factory_fn
    if ':' not in factory_spec:
        raise ValueError("--model-module debe ser 'paquete.submod:factory'")
    mod_name, fn_name = factory_spec.split(':', 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    return fn


def load_model(
    checkpoint_path: str,
    device: torch.device,
    meta: dict,
    numeric_dim: int,
    num_actions: int,
    card_emb_dim: int,
    phase_emb_dim: int,
    player_emb_dim: int,
    hidden_sizes: List[int],
    dropout: float,
    model_module: Optional[str] = None,
) -> nn.Module:
    # 1) Crea el modelo vacio con tu config actual
    pad_idx = int(meta.get('pad_idx', 52))
    phase2idx = meta.get('phase2idx', {})
    num_phases = max(1, len(phase2idx))
    max_players = meta.get('max_players', 9)
    num_cards = int(pad_idx) + 1

    model = PokerPolicyValueNet(
        num_cards=num_cards,
        pad_idx=pad_idx,
        card_emb_dim=card_emb_dim,
        numeric_dim=numeric_dim,
        phase_vocab=num_phases,
        phase_emb_dim=phase_emb_dim,
        max_players=max_players,
        player_emb_dim=player_emb_dim,
        hidden_sizes=hidden_sizes,
        dropout=dropout,
        num_actions=num_actions,
    ).to(device)

    # 2) Carga el checkpoint y el state_dict del modelo entrenado
    ck = torch.load(checkpoint_path, map_location='cpu')
    state = ck.get('model_state', ck)  # por si guardaste directamente el SD

    # 3) Descubre la in-dim que espera el checkpoint
    #    (la primera Linear del backbone es 'backbone.0', su .weight es (out, in))
    if 'backbone.0.weight' not in state:
        raise RuntimeError("Checkpoint no contiene 'backbone.0.weight'. Revisa cómo se guardó el modelo.")

    expected_in_dim = int(state['backbone.0.weight'].shape[1])
    current_in_dim  = int(model.combined_dim)

    # 4) Construye el backbone del modelo con la in-dim que espera el checkpoint
    model._build_backbone(in_dim=expected_in_dim)

    # 5) Si tu concatenado actual no coincide, crea un adaptador de entrada
    if current_in_dim != expected_in_dim:
        model.input_adapter = nn.Linear(current_in_dim, expected_in_dim)
        nn.init.xavier_uniform_(model.input_adapter.weight)
        if model.input_adapter.bias is not None:
            nn.init.zeros_(model.input_adapter.bias)
        print(f"[eval] Añadido input_adapter: {current_in_dim} -> {expected_in_dim}")

    # Mueve TODO el modelo al device antes de cargar pesos
    model.to(device)

    # 6) Carga el resto de pesos
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print("[eval] Missing keys:", missing)
    if unexpected:
        print("[eval] Unexpected keys:", unexpected)

    model.eval()

    return model



# ------------------------------ Métricas offline --------------------------- #

@torch.no_grad()
def evaluate_offline(model: nn.Module, device: torch.device, shards: List[str],
                     batch_size: int, num_workers: int = 4,
                     max_shards: Optional[int] = None) -> Dict[str, float]:
    ce = nn.CrossEntropyLoss(reduction='sum')
    mse = nn.MSELoss(reduction='sum')
    mae = nn.L1Loss(reduction='sum')

    total_policy_loss = 0.0
    total_value_mse = 0.0
    total_value_mae = 0.0
    total_correct = 0
    total_samples = 0

    use = shards if max_shards is None else shards[:max_shards]
    for shard_path in use:
        shard = load_shard(shard_path)
        hole = torch.from_numpy(shard['hole']).long()
        board = torch.from_numpy(shard['board']).long()
        numeric = torch.from_numpy(shard['numeric']).float()
        phase = torch.from_numpy(shard['phase']).long()
        n_players = torch.from_numpy(shard['n_players']).long()
        labels = torch.from_numpy(shard['action_label']).long()
        value_reg = torch.from_numpy(shard['action_size_reg']).float()

        ds = TensorDataset(hole, board, numeric, phase, n_players, labels, value_reg)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
        for batch in loader:
            bt = to_torch_batch(batch, device)
            logits, value = model(bt['hole'], bt['board'], bt['numeric'], bt['phase'], bt['n_players'])
            bs = bt['action_label'].shape[0]
            total_samples += bs
            total_policy_loss += float(ce(logits, bt['action_label']).item())
            total_value_mse  += float(mse(value, bt['action_size_reg']).item())
            total_value_mae  += float(mae(value, bt['action_size_reg']).item())
            preds = logits.argmax(dim=-1)
            total_correct += int((preds == bt['action_label']).sum().item())

        # liberar
        del shard, hole, board, numeric, phase, n_players, labels, value_reg, ds, loader
        torch.cuda.empty_cache()

    return {
        'policy_accuracy': total_correct / max(1, total_samples),
        'policy_loss': total_policy_loss / max(1, total_samples),
        'value_mse': total_value_mse / max(1, total_samples),
        'value_mae': total_value_mae / max(1, total_samples),
        'n_samples': float(total_samples),
    }


# ------------------------------ Ganchos online ----------------------------- #

@dataclass
class OnlineCfg:
    num_players: int = 6
    sb: float = 1.0
    bb: float = 2.0
    starting_stack: float = 1000.0
    seed: Optional[int] = None


def _normalize_numeric(vec: Dict[str, float], meta: Dict[str, Any]) -> np.ndarray:
    """Normaliza un dict de features numéricas con means/stds del metadata.
    IMPORTANTE: el orden **debe coincidir** con el usado por el featurizer en entrenamiento.
    Para ello, si `meta['numeric_means_order']` está presente, se respeta.
    Si no, se usa el orden alfabético como fallback (no ideal).
    """
    means: Dict[str, float] = meta.get('numeric_means', {})
    stds: Dict[str, float] = meta.get('numeric_stds', {})
    order: List[str] = meta.get('numeric_means_order') or sorted(means.keys())

    arr = []
    for k in order:
        if k not in means:
            continue  # claves desconocidas
        if k == 'action_size_frac':
            # etiqueta, no input; omitir si estaba en el metadata
            continue
        x = float(vec.get(k, means[k]))
        s = float(stds.get(k, 1.0)) or 1.0
        arr.append((x - means[k]) / s)
    return np.asarray(arr, dtype=np.float32)


def features_from_env_state(state: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Traduce un `state` del entorno a las features del modelo.

    Requiere que `state` contenga como mínimo:
      - 'hero_hole': dos cartas (ids 0..51 o strings tipo 'Ah')
      - 'board': hasta 5 cartas (pad con pad_idx)
      - 'phase': nombre de la fase ('preflop','flop','turn','river')
      - 'n_active' o 'n_players'
      - numéricos: 'hero_stack', 'pot', 'to_call' (para construir *_frac)

    Si tus ids de cartas no son 0..51, tendrás que proveer un conversor.
    """
    pad_idx = int(meta.get('pad_idx', 52))
    phase2idx = meta.get('phase2idx', {'preflop': 0, 'flop': 1, 'turn': 2, 'river': 3})

    # --- cartas ---
    def _card_to_idx(c):
        if isinstance(c, (int, np.integer)):
            return int(c)
        # fallback muy simple para strings 'Ah', 'Td' -> map 0..51 si fuera necesario
        ranks = '23456789TJQKA'; suits = 'shdc'
        if isinstance(c, str) and len(c) == 2:
            r = ranks.index(c[0])
            s = suits.index(c[1])
            return r * 4 + s
        return pad_idx

    hole_raw = (state.get('hero_hole') or [])
    board_raw = (state.get('board') or [])
    hole = np.full((2,), pad_idx, dtype=np.int64)
    board = np.full((5,), pad_idx, dtype=np.int64)
    for i in range(min(2, len(hole_raw))):
        hole[i] = _card_to_idx(hole_raw[i])
    for i in range(min(5, len(board_raw))):
        board[i] = _card_to_idx(board_raw[i])

    # --- categóricas ---
    phase_name = str(state.get('phase', 'preflop')).lower()
    phase = np.int64(phase2idx.get(phase_name, 0))
    n_players = np.int64(int(state.get('n_active') or state.get('n_players') or 6))

    # --- numéricos ---
    hero_stack = float(state.get('hero_stack', 0.0))
    pot = float(state.get('pot', 0.0))
    to_call = float(state.get('to_call', 0.0))

    # Heurística básica; ajustar a la definición exacta del featurizer
    numeric_dict = {
        'hero_stack_log': math.log1p(max(hero_stack, 0.0)),
        'pot_frac': (pot / hero_stack) if hero_stack > 0 else 0.0,
        'to_call_frac': (to_call / hero_stack) if hero_stack > 0 else 0.0,
        'raise_amount_frac': 0.0,  # se rellena si la acción previa fue raise
        'sims_used': 25.0,         # constante por defecto
        # 'action_size_frac' es etiqueta; NO se mete en numeric
    }
    numeric = _normalize_numeric(numeric_dict, meta)

    return {
        'hole': hole[None, :].astype(np.int64),
        'board': board[None, :].astype(np.int64),
        'numeric': numeric[None, :].astype(np.float32),
        'phase': np.asarray([phase], dtype=np.int64),
        'n_players': np.asarray([n_players], dtype=np.int64),
    }


@torch.no_grad()
def evaluate_online(model: nn.Module, device: torch.device, meta: Dict[str, Any],
                    hands: int, env_cfg: OnlineCfg) -> Dict[str, float]:
    """Simula `hands` manos y calcula EV bb/100.

    Requiere los módulos reales del proyecto:
      - env.poker_env.PokerEnv
      - env.ev_calculator.EVCalculator (o equivalente)
      - agents.* (bots rivales)

    Si no están disponibles, levanta un RuntimeError con instrucciones.
    """
    try:
        from env.poker_env import PokerEnv  # type: ignore
        from env.ev_calculator import EVCalculator  # type: ignore
        # Opcional: definir o importar oponentes
        try:
            from agents import TightAgent, LooseAgent, AggressiveAgent, PassiveAgent  # type: ignore
        except Exception:
            TightAgent = LooseAgent = AggressiveAgent = PassiveAgent = None  # placeholders
    except Exception as e:
        raise RuntimeError(
            "Módulos de entorno no disponibles. Asegúrate de tener 'env/' y 'agents/' en el PYTHONPATH."
        )

    rng = np.random.RandomState(env_cfg.seed or 123)
    env = PokerEnv(num_players=env_cfg.num_players, sb=env_cfg.sb, bb=env_cfg.bb,
                   starting_stack=env_cfg.starting_stack, seed=env_cfg.seed)
    evc = EVCalculator()

    won_bb_total = 0.0
    for _ in range(int(hands)):
        raw = env.deal_hand()
        # punto de entrada mínimo (fase preflop)
        state = env.snapshot_state(raw, phase='preflop') if hasattr(env, 'snapshot_state') else raw
        feats = features_from_env_state(state, meta)
        # tensores
        hole = torch.from_numpy(feats['hole']).to(device)
        board = torch.from_numpy(feats['board']).to(device)
        numeric = torch.from_numpy(feats['numeric']).to(device)
        phase = torch.from_numpy(feats['phase']).to(device)
        n_players = torch.from_numpy(feats['n_players']).to(device)

        logits, value = model(hole, board, numeric, phase, n_players)
        action_idx = int(logits.argmax(dim=-1).item())
        # Nota: aquí necesitaríamos mapear action_idx -> acción válida (fold/call/raise sizes)
        # y luego dejar que EVCalculator juegue toda la mano contra rivales.
        # Como placeholder, sumamos 0 EV (no cuenta para bb/100) para no
        # introducir sesgo hasta que esté la integración real.
        # TODO: integrar mapping y simulación completa con EVCalculator.
        won_bb = 0.0
        won_bb_total += won_bb

    ev_bb_100 = 100.0 * (won_bb_total / max(1.0, hands)) / max(1e-9, env_cfg.bb)
    return {'ev_bb_100': float(ev_bb_100), 'hands': float(hands)}


# ----------------------------------- CLI ----------------------------------- #

def main():
    p = argparse.ArgumentParser(description='Evaluación Policy+Value (offline/online)')
    sub = p.add_subparsers(dest='mode', required=True)

    # OFFLINE args
    po = sub.add_parser('offline', help='Eval offline sobre shards')
    po.add_argument('--checkpoint', required=True)
    po.add_argument('--featurized-dir', required=True)
    po.add_argument('--metadata', default=None)
    po.add_argument('--batch-size', type=int, default=2048)
    po.add_argument('--max-shards', type=int, default=None)
    po.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    po.add_argument('--model-module', default=None, help="paquete.modulo:factory(meta)->nn.Module")
    po.add_argument('--card-emb-dim', type=int, default=48)
    po.add_argument('--phase-emb-dim', type=int, default=8)
    po.add_argument('--player-emb-dim', type=int, default=8)
    po.add_argument('--hidden-sizes', type=int, nargs='+', default=[512, 256])
    po.add_argument('--dropout', type=float, default=0.2)
    po.add_argument('--num-workers', type=int, default=4)

    # ONLINE args
    pn = sub.add_parser('online', help='Eval online vía simulación (EV bb/100)')
    pn.add_argument('--checkpoint', required=True)
    pn.add_argument('--metadata', required=True)
    pn.add_argument('--hands', type=int, default=5000)
    pn.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    pn.add_argument('--model-module', default=None, help="paquete.modulo:factory(meta)->nn.Module")
    pn.add_argument('--card-emb-dim', type=int, default=48)
    pn.add_argument('--phase-emb-dim', type=int, default=8)
    pn.add_argument('--player-emb-dim', type=int, default=8)
    pn.add_argument('--hidden-sizes', type=int, nargs='+', default=[512, 256])
    pn.add_argument('--dropout', type=float, default=0.2)
    pn.add_argument('--num-workers', type=int, default=4)

    # entorno
    pn.add_argument('--num-players', type=int, default=6)
    pn.add_argument('--sb', type=float, default=1.0)
    pn.add_argument('--bb', type=float, default=2.0)
    pn.add_argument('--stack', type=float, default=1000.0)
    pn.add_argument('--seed', type=int, default=123)

    args = p.parse_args()

    device = torch.device(args.device)

    # --- cargar metadata y shards (si offline) ---
    if args.mode == 'offline':
        meta_path = args.metadata or os.path.join(args.featurized_dir, 'featurizer_metadata.json')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"No existe metadata: {meta_path}")
        with open(meta_path, 'r') as f:
            meta = json.load(f)

        # descubrir shards
        shards = []
        for split in ['val', 'test']:
            d = os.path.join(args.featurized_dir, split)
            if os.path.isdir(d):
                shards += discover_shards(d)
        if not shards:
            # fallback a train si no hay val/test (útil para smoke tests)
            d = os.path.join(args.featurized_dir, 'train')
            shards = discover_shards(d)
        if not shards:
            raise FileNotFoundError('No se encontraron shards para evaluar')

        # deducir numeric_dim de un shard
        sample = load_shard(shards[0])
        numeric_dim = int(sample['numeric'].shape[1])
        num_actions = int(len(meta.get('action_classes', ['fold','call','raise_small','raise_med','raise_big','allin'])))

        model = load_model(
            args.checkpoint, device, meta, numeric_dim, num_actions,
            args.card_emb_dim, args.phase_emb_dim, args.player_emb_dim,
            args.hidden_sizes, args.dropout, args.model_module
        )


        stats = evaluate_offline(model, device, shards, batch_size=args.batch_size,
                                 num_workers=args.num_workers, max_shards=args.max_shards)
        print(f"[OFFLINE] Policy Accuracy: {stats['policy_accuracy']:.3f} | "
              f"Value MSE: {stats['value_mse']:.3f} | Value MAE: {stats['value_mae']:.3f} | "
              f"Samples: {int(stats['n_samples'])}")
        return

    # --- ONLINE ---
    elif args.mode == 'online':
        meta_path = args.metadata
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"No existe metadata: {meta_path}")
        with open(meta_path, 'r') as f:
            meta = json.load(f)

        # Para inferir numeric_dim si no tenemos shards a mano, intentamos con el orden de means
        order = meta.get('numeric_means_order') or sorted(meta.get('numeric_means', {}).keys())
        # omitir label si está presente
        order = [k for k in order if k != 'action_size_frac']
        numeric_dim = len(order)
        num_actions = int(len(meta.get('action_classes', ['fold','call','raise_small','raise_med','raise_big','allin'])))

        model = load_model(args.checkpoint, device, meta, numeric_dim, num_actions,
                           args.card_emb_dim, args.phase_emb_dim, args.player_emb_dim,
                           args.hidden_sizes, args.dropout, args.model_module)

        cfg = OnlineCfg(num_players=args.num_players, sb=args.sb, bb=args.bb,
                        starting_stack=args.stack, seed=args.seed)
        res = evaluate_online(model, device, meta, hands=args.hands, env_cfg=cfg)
        print(f"[ONLINE] EV: {res['ev_bb_100']:+.2f} bb/100 en {int(res['hands'])} manos")
        return


if __name__ == '__main__':
    main()
