#!/usr/bin/env python3
"""
evaluate_checkpoint.py

Evaluador externo e independiente para checkpoints generados por train_policy.py.
No modifica train_policy.py. Lee featurizer_metadata.json para reconstruir
arquitectura idéntica y evalúa el checkpoint sobre el split elegido.

Uso:
python evaluate_checkpoint.py \
  --featurized-dir data/featurized \
  --checkpoint runs/sup_policy_value/checkpoint_best.pt \
  --split test \
  --batch-size 256 \
  --device cuda \
  --num-workers 8 \
  --out runs/sup_policy_value/eval_test.json
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import time
import typing as t
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# -------------------- Helpers --------------------


def discover_shards(split_dir: str, exts: Tuple[str, ...] = (".pt", ".npz")) -> List[str]:
    files: List[str] = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(split_dir, f"*{ext}")))
    files = sorted(files)
    return files


def load_shard(path: str) -> Dict[str, np.ndarray]:
    """Carga un shard .pt (torch.save dict) o .npz y devuelve numpy arrays."""
    if path.endswith(".pt"):
        loaded = torch.load(path, map_location="cpu")
        out: Dict[str, np.ndarray] = {}
        if isinstance(loaded, dict):
            for k, v in loaded.items():
                if torch.is_tensor(v):
                    out[k] = v.cpu().numpy()
                else:
                    out[k] = np.asarray(v)
            return out
        else:
            raise RuntimeError(f"Formato .pt inesperado en {path}: se esperaba dict, se obtuvo {type(loaded)}")
    elif path.endswith(".npz"):
        npz = np.load(path, allow_pickle=True)
        return {k: npz[k] for k in npz.files}
    else:
        raise ValueError(f"Unsupported shard format: {path}")


def safe_int(x):
    try:
        return int(x)
    except Exception:
        return None


# -------------------- Model --------------------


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

        combined_dim = (2 * card_emb_dim) + card_emb_dim + phase_emb_dim + player_emb_dim + numeric_dim

        mlp_layers: List[nn.Module] = []
        prev = combined_dim
        for h in hidden_sizes:
            mlp_layers.append(nn.Linear(prev, h))
            mlp_layers.append(nn.GELU())
            mlp_layers.append(nn.LayerNorm(h))
            mlp_layers.append(nn.Dropout(dropout))
            prev = h
        self.backbone = nn.Sequential(*mlp_layers)

        self.policy_head = nn.Linear(prev, num_actions)
        self.value_head = nn.Linear(prev, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, hole: torch.Tensor, board: torch.Tensor, numeric: torch.Tensor, phase: torch.Tensor, n_players: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.card_emb(hole[:, 0])
        h1 = self.card_emb(hole[:, 1])
        hole_repr = torch.cat([h0, h1], dim=-1)

        b_emb = self.card_emb(board)  # (B,5,E)
        board_repr = b_emb.mean(dim=1)

        phase_e = self.phase_emb(phase)
        player_e = self.player_emb(n_players)

        x = torch.cat([hole_repr, board_repr, phase_e, player_e, numeric], dim=-1)
        x = self.backbone(x)
        logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value


# -------------------- Evaluation --------------------


@torch.no_grad()
def evaluate_model(model: nn.Module, device: torch.device, shards: List[str], batch_size: int = 256, num_workers: int = 4, max_shards: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    mse = nn.MSELoss(reduction="sum")

    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_samples = 0
    total_correct = 0

    shard_iter = shards if max_shards is None else shards[:max_shards]
    for shard_path in shard_iter:
        shard = load_shard(shard_path)
        # keys expected: hole, board, numeric, phase, n_players, action_label, action_size_reg
        required = ["hole", "board", "numeric", "phase", "n_players", "action_label", "action_size_reg"]
        for k in required:
            if k not in shard:
                raise KeyError(f"Shard {shard_path} missing key '{k}'")

        hole = shard["hole"].astype(np.int64)
        board = shard["board"].astype(np.int64)
        numeric = shard["numeric"].astype(np.float32)
        phase = shard["phase"].astype(np.int64)
        n_players = shard["n_players"].astype(np.int64)
        labels = shard["action_label"].astype(np.int64)
        value_reg = shard["action_size_reg"].astype(np.float32)

        dataset = TensorDataset(
            torch.from_numpy(hole),
            torch.from_numpy(board),
            torch.from_numpy(numeric),
            torch.from_numpy(phase),
            torch.from_numpy(n_players),
            torch.from_numpy(labels),
            torch.from_numpy(value_reg),
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

        for batch in loader:
            hole_b = batch[0].to(device, non_blocking=True)
            board_b = batch[1].to(device, non_blocking=True)
            numeric_b = batch[2].to(device, non_blocking=True)
            phase_b = batch[3].to(device, non_blocking=True)
            n_players_b = batch[4].to(device, non_blocking=True)
            labels_b = batch[5].to(device, non_blocking=True)
            value_b = batch[6].to(device, non_blocking=True)

            logits, value = model(hole_b, board_b, numeric_b, phase_b, n_players_b)

            bs = labels_b.shape[0]
            total_samples += bs
            total_policy_loss += float(ce(logits, labels_b).item())
            total_value_loss += float(mse(value, value_b).item())
            preds = logits.argmax(dim=-1)
            total_correct += int((preds == labels_b).sum().item())

        # cleanup
        del shard, hole, board, numeric, phase, n_players, labels, value_reg, dataset, loader
        torch.cuda.empty_cache()

    avg_policy_loss = total_policy_loss / max(1, total_samples)
    avg_value_loss = total_value_loss / max(1, total_samples)
    acc = total_correct / max(1, total_samples)
    return {"policy_loss": avg_policy_loss, "value_loss": avg_value_loss, "accuracy": acc, "samples": int(total_samples)}


# -------------------- CLI / Main --------------------


def main():
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on a featurized split (independent script).")
    p.add_argument("--featurized-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-shards", type=int, default=None)
    p.add_argument("--out", default=None, help="Optional JSON file to save metrics")
    args = p.parse_args()

    featurized_dir = args.featurized_dir
    meta_path = os.path.join(featurized_dir, "featurizer_metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"featurizer_metadata.json not found at {meta_path}")

    with open(meta_path, "r") as f:
        meta = json.load(f)

    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    ck = torch.load(args.checkpoint, map_location="cpu")
    model_state = ck.get("model_state", ck)  # compatibility if checkpoint saved state_dict directly

    # Prefer metadata but fallback to checkpoint shapes
    pad_idx = int(meta.get("pad_idx", meta.get("pad_index", meta.get("padding_idx", 52))))
    num_cards_meta = safe_int(meta.get("num_cards") or meta.get("card_vocab_size") or (pad_idx + 1))
    card_emb_dim_meta = safe_int(meta.get("card_emb_dim") or meta.get("card_embedding_dim"))
    phase2idx = meta.get("phase2idx") or meta.get("phase_vocab") or {}
    phase_vocab_meta = len(phase2idx) if isinstance(phase2idx, dict) and phase2idx else safe_int(meta.get("phase_vocab"))
    player_emb_dim_meta = safe_int(meta.get("player_emb_dim"))
    numeric_dim_meta = safe_int(meta.get("numeric_dim") or (meta.get("numeric_shape", [])[1] if meta.get("numeric_shape") else None))
    num_actions_meta = safe_int(meta.get("num_actions") or (len(meta.get("action_classes")) if meta.get("action_classes") else None))
    hidden_sizes_meta = meta.get("hidden_sizes")

    # Infer missing params from model_state if possible
    # Check for card emb weight in model_state keys
    card_emb_key = None
    for k in model_state.keys():
        if k.endswith("card_emb.weight") or k.endswith("card_emb.weight".replace(".", "_")):
            card_emb_key = k
            break
    if card_emb_key is None:
        # search likely key names
        for k in model_state.keys():
            if "card_emb" in k and "weight" in k:
                card_emb_key = k
                break

    num_cards_ck = None
    card_emb_dim_ck = None
    if card_emb_key is not None:
        w = model_state[card_emb_key]
        if isinstance(w, torch.Tensor):
            num_cards_ck, card_emb_dim_ck = w.shape[0], w.shape[1]
        else:
            # numpy array or list
            try:
                arr = np.asarray(w)
                num_cards_ck, card_emb_dim_ck = int(arr.shape[0]), int(arr.shape[1])
            except Exception:
                pass

    # phase emb inference
    phase_emb_key = None
    for k in model_state.keys():
        if "phase_emb.weight" in k:
            phase_emb_key = k
            break
    phase_vocab_ck = None
    if phase_emb_key:
        we = model_state[phase_emb_key]
        try:
            phase_vocab_ck = int(we.shape[0])
        except Exception:
            pass

    # player emb inference
    player_emb_key = None
    for k in model_state.keys():
        if "player_emb.weight" in k:
            player_emb_key = k
            break
    max_players_ck = None
    player_emb_dim_ck = None
    if player_emb_key:
        we = model_state[player_emb_key]
        try:
            max_players_ck = int(we.shape[0]) - 1
            player_emb_dim_ck = int(we.shape[1])
        except Exception:
            pass

    # num_actions inference from policy_head if missing
    policy_head_key = None
    for k in model_state.keys():
        if k.endswith("policy_head.weight") or "policy_head.weight" in k:
            policy_head_key = k
            break
    num_actions_ck = None
    if policy_head_key:
        w = model_state[policy_head_key]
        try:
            num_actions_ck = int(w.shape[0])
        except Exception:
            pass

    # Choose final params (prefer metadata)
    num_cards = int(num_cards_meta) if num_cards_meta is not None else int(num_cards_ck) if num_cards_ck is not None else (pad_idx + 1)
    card_emb_dim = int(card_emb_dim_meta) if card_emb_dim_meta is not None else int(card_emb_dim_ck) if card_emb_dim_ck is not None else 32
    phase_vocab = int(phase_vocab_meta) if phase_vocab_meta is not None else int(phase_vocab_ck) if phase_vocab_ck is not None else max(1, 4)
    player_emb_dim = int(player_emb_dim_meta) if player_emb_dim_meta is not None else int(player_emb_dim_ck) if player_emb_dim_ck is not None else 8
    max_players = int(meta.get("max_players") or max_players_ck or 9)
    num_actions = int(num_actions_meta) if num_actions_meta is not None else int(num_actions_ck) if num_actions_ck is not None else 6

    # numeric dim fallback: inspect first shard of the requested split
    split_dir = os.path.join(featurized_dir, args.split)
    shard_files = discover_shards(split_dir)
    if not shard_files:
        raise FileNotFoundError(f"No shards found for split '{args.split}' in {split_dir}")
    if numeric_dim_meta is None:
        # inspect first shard
        sample = load_shard(shard_files[0])
        numeric_dim = int(sample["numeric"].shape[1])
    else:
        numeric_dim = int(numeric_dim_meta)

    # Print diagnostics
    print("Using metadata vs checkpoint (inferred) values:")
    print(f"  pad_idx: {pad_idx}")
    print(f"  num_cards: meta={num_cards_meta}  ck_infer={num_cards_ck}  -> USING {num_cards}")
    print(f"  card_emb_dim: meta={card_emb_dim_meta}  ck_infer={card_emb_dim_ck}  -> USING {card_emb_dim}")
    print(f"  phase_vocab: meta={phase_vocab_meta}  ck_infer={phase_vocab_ck}  -> USING {phase_vocab}")
    print(f"  max_players: meta={meta.get('max_players')}  ck_infer={max_players_ck}  -> USING {max_players}")
    print(f"  player_emb_dim: meta={player_emb_dim_meta}  ck_infer={player_emb_dim_ck}  -> USING {player_emb_dim}")
    print(f"  numeric_dim: meta={numeric_dim_meta}  inferred_from_shard -> USING {numeric_dim}")
    print(f"  num_actions: meta={num_actions_meta}  ck_infer={num_actions_ck}  -> USING {num_actions}")
    print(f"  hidden_sizes (meta): {hidden_sizes_meta}")

    # Build model
    hidden_sizes = hidden_sizes_meta if isinstance(hidden_sizes_meta, list) else [512, 256]
    model = PokerPolicyValueNet(
        num_cards=num_cards,
        pad_idx=pad_idx,
        card_emb_dim=card_emb_dim,
        numeric_dim=numeric_dim,
        phase_vocab=phase_vocab,
        phase_emb_dim=int(meta.get("phase_emb_dim", 8)),
        max_players=max_players,
        player_emb_dim=player_emb_dim,
        hidden_sizes=hidden_sizes,
        dropout=float(meta.get("dropout", 0.2)),
        num_actions=num_actions,
    )

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model.to(device)

    # Load model_state safely
    # model_state might be either state_dict or {'model_state': state_dict, ...}
    if isinstance(model_state, dict) and all(isinstance(v, (torch.Tensor, np.ndarray, list)) for v in model_state.values()) and ("model_state" not in ck):
        # Looks like model_state is already a state_dict
        state_dict = model_state
    elif isinstance(ck, dict) and "model_state" in ck:
        state_dict = ck["model_state"]
    else:
        # try ck directly
        state_dict = ck if isinstance(ck, dict) else {}

    # Transform numpy arrays in state_dict to tensors if needed
    sd = {}
    for k, v in state_dict.items():
        if isinstance(v, np.ndarray):
            sd[k] = torch.from_numpy(v)
        elif isinstance(v, list):
            try:
                sd[k] = torch.tensor(v)
            except Exception:
                sd[k] = v
        else:
            sd[k] = v
    try:
        model.load_state_dict(sd, strict=False)
    except Exception as e:
        print("Warning: load_state_dict(strict=False) raised:", e)
        # load loosely: keep only keys that match shapes
        own_state = model.state_dict()
        filtered = {}
        for k, v in sd.items():
            if k in own_state:
                try:
                    if isinstance(v, torch.Tensor) and own_state[k].shape == v.shape:
                        filtered[k] = v
                except Exception:
                    pass
        own_state.update(filtered)
        model.load_state_dict(own_state, strict=False)
        print(f"Loaded subset of state_dict keys ({len(filtered)}/{len(own_state)})")

    # Evaluate
    shards = discover_shards(split_dir)
    print(f"Evaluating checkpoint: {args.checkpoint} on split {args.split} ({len(shards)} shards)")
    t0 = time.time()
    stats = evaluate_model(model, device, shards, batch_size=args.batch_size, num_workers=args.num_workers, max_shards=args.max_shards)
    elapsed = time.time() - t0

    out = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "policy_loss": float(stats["policy_loss"]),
        "value_loss": float(stats["value_loss"]),
        "accuracy": float(stats["accuracy"]),
        "samples": int(stats["samples"]),
        "elapsed_sec": float(elapsed),
    }
    print("Evaluation results:")
    print(json.dumps(out, indent=2))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print("Saved metrics to", args.out)


if __name__ == "__main__":
    main()
