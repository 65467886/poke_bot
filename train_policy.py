# train_policy.py — Optimizado para máxima calidad
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model_wrapper import PolicyValueNet
from trainer_xgb import PokerDataset

def init_weights(m):
    """Inicializa pesos con Kaiming para GELU/ReLU, mejor que Xavier para MLP."""
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def train_one_epoch(model, loader, optimizer, device, scaler, grad_accum, grad_clip, epoch, writer):
    model.train()
    total_loss = 0
    total_batches = len(loader)

    for i, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.cuda.amp.autocast(enabled=scaler is not None):
            logits, values = model(batch['hole'], batch['board'], batch['numeric'],
                                   batch['phase'], batch['n_players'])
            # Loss de política
            policy_loss = F.cross_entropy(logits, batch['action'])
            # Loss de valor
            value_loss = F.mse_loss(values.squeeze(-1), batch['value'])
            loss = policy_loss + value_loss_coef * value_loss

        if scaler:
            scaler.scale(loss / grad_accum).backward()
        else:
            (loss / grad_accum).backward()

        if (i + 1) % grad_accum == 0:
            if grad_clip > 0:
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item()

    avg_loss = total_loss / total_batches
    writer.add_scalar('Loss/train', avg_loss, epoch)
    return avg_loss

@torch.no_grad()
def evaluate(model, loader, device, epoch, writer):
    model.eval()
    total_loss = 0
    total_batches = len(loader)
    correct = defaultdict(int)
    total = defaultdict(int)
    entropy_sum = 0.0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits, values = model(batch['hole'], batch['board'], batch['numeric'],
                               batch['phase'], batch['n_players'])
        policy_loss = F.cross_entropy(logits, batch['action'])
        value_loss = F.mse_loss(values.squeeze(-1), batch['value'])
        loss = policy_loss + value_loss_coef * value_loss
        total_loss += loss.item()

        preds = logits.argmax(dim=-1)
        for t, p in zip(batch['action'].tolist(), preds.tolist()):
            total[t] += 1
            if t == p:
                correct[t] += 1

        entropy_sum += -(F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1)).sum(dim=1).mean().item()

    avg_loss = total_loss / total_batches
    avg_entropy = entropy_sum / total_batches
    writer.add_scalar('Loss/val', avg_loss, epoch)
    writer.add_scalar('Policy/entropy', avg_entropy, epoch)

    for action_id, cnt in total.items():
        acc = correct[action_id] / cnt if cnt > 0 else 0
        writer.add_scalar(f'Accuracy/action_{action_id}', acc, epoch)

    return avg_loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--featurized-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--card-emb-dim", type=int, default=48)
    parser.add_argument("--phase-emb-dim", type=int, default=8)
    parser.add_argument("--player-emb-dim", type=int, default=8)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[512, 256])
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--value-loss-coef", type=float, default=0.5)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    meta_path = Path(args.featurized_dir) / "featurizer_metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)

    dataset_train = PokerDataset(args.featurized_dir, split='train')
    dataset_val = PokerDataset(args.featurized_dir, split='val')

    loader_train = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    loader_val = DataLoader(dataset_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = PolicyValueNet(
        num_cards=52,
        card_emb_dim=args.card_emb_dim,
        phase_emb_dim=args.phase_emb_dim,
        player_emb_dim=args.player_emb_dim,
        numeric_size=len(meta["numeric_means"]),
        action_count=len(meta["action_classes"]),
        hidden_sizes=args.hidden_sizes,
        dropout=args.dropout,
        pad_idx=meta["pad_idx"]
    ).to(args.device)
    model.apply(init_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler() if args.use_amp else None

    writer = SummaryWriter(log_dir=str(Path(args.out_dir) / "logs"))

    best_val_loss = float('inf')
    value_loss_coef = args.value_loss_coef

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loader_train, optimizer, args.device, scaler,
                                     args.grad_accum, args.grad_clip, epoch, writer)
        val_loss = evaluate(model, loader_val, args.device, epoch, writer)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), Path(args.out_dir) / "checkpoint_best.pt")

    writer.close()
