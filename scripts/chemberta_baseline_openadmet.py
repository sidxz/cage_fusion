#!/usr/bin/env python
"""
scripts/chemberta_baseline_openadmet.py
========================================
ChemBERTa-only ablation baseline for the OpenADMET ExpansionRx benchmark.

Architecture: frozen ChemBERTa token embeddings (mean-pooled) → 2-layer MLP.
No graph encoder, no auxiliary RDKit features, no cross-attention.

This gives a clean single-modality upper bound for the sequence encoder,
complementing the ChemProp + CheMeleon graph-only baseline.

Usage
-----
    uv run python scripts/chemberta_baseline_openadmet.py

    # Custom options:
    uv run python scripts/chemberta_baseline_openadmet.py \\
        --epochs 100 --hidden-dim 512 --lr 3e-4

Output (all under /data-1/chemberta-admet/)
-------------------------------------------
    checkpoints/best_model.pt
    submissions/
        evaluation_report.csv
        submission.csv           (original units)
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from cage_fusion.data import CageFusionDataModule
from cage_fusion.benchmarks.openadmet.data_loader import load_openadmet, OPENADMET_LABEL_COLS
from cage_fusion.benchmarks.openadmet.preprocessing import forward_transform, inverse_transform
from cage_fusion.benchmarks.openadmet.marae import compute_marae, print_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chemberta_baseline")

ROOT           = "/data-1/chemberta-admet"
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
SUBMISSION_DIR = os.path.join(ROOT, "submissions")
DATASET_DIR    = os.path.join(ROOT, "datasets")
FEATURE_DIR    = os.path.join(ROOT, "features")

SEQ_CHECKPOINT   = "DeepChem/ChemBERTa-77M-MTR"
LABEL_COLS       = OPENADMET_LABEL_COLS
LEADERBOARD_TOP1 = 0.5113


# ── Model ─────────────────────────────────────────────────────────────────────

class ChemBERTaFFN(nn.Module):
    """Mean-pooled ChemBERTa embeddings → MLP regression head.

    Args:
        emb_dim:    Dimension of ChemBERTa token embeddings (384 for 77M-MTR).
        hidden_dim: Width of the hidden MLP layers.
        n_tasks:    Number of regression targets.
        dropout:    Dropout rate applied after each hidden layer.
    """

    def __init__(self, emb_dim: int, hidden_dim: int, n_tasks: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_tasks),
        )

    def forward(self, token_embs: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_embs: (B, L, D) pre-computed ChemBERTa token embeddings.
            attn_mask:  (B, L)   attention mask (1 = real token, 0 = padding).

        Returns:
            (B, n_tasks) predictions.
        """
        mask = attn_mask.unsqueeze(-1).float()                         # (B, L, 1)
        pooled = (token_embs * mask).sum(1) / mask.sum(1).clamp(min=1)  # (B, D)
        return self.net(pooled)


# ── Training utilities ────────────────────────────────────────────────────────

def _masked_mse(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """MSE loss ignoring NaN targets (multi-task with missing labels)."""
    mask = ~torch.isnan(targets)
    if not mask.any():
        return preds.sum() * 0.0
    return F.mse_loss(preds[mask], targets[mask])


def _run_epoch(model, loader, device, optimizer=None):
    """Run one epoch; returns (mean_loss, all_preds, all_labels) in numpy."""
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss, n_samples = 0.0, 0
    all_preds, all_labels = [], []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for batch in loader:
            _, token_embs, attn_mask, _, labels, _, _, _, _ = batch
            token_embs = token_embs.to(device)
            attn_mask  = attn_mask.to(device)
            labels     = labels.to(device)

            preds = model(token_embs, attn_mask)
            loss  = _masked_mse(preds, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            n = len(labels)
            total_loss += loss.item() * n
            n_samples  += n
            all_preds.append(preds.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

    preds_arr  = np.vstack(all_preds)
    labels_arr = np.vstack(all_labels)
    return total_loss / max(n_samples, 1), preds_arr, labels_arr


# ── Args ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="ChemBERTa-only OpenADMET baseline")
    p.add_argument("--epochs",      type=int,   default=100)
    p.add_argument("--batch-size",  type=int,   default=64)
    p.add_argument("--hidden-dim",  type=int,   default=384,
                   help="Hidden width of the MLP head.")
    p.add_argument("--dropout",     type=float, default=0.1)
    p.add_argument("--lr",          type=float, default=3e-4)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--patience",    type=int,   default=20,
                   help="Early stopping patience (epochs).")
    p.add_argument("--val-split",   type=float, default=0.15)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--num-workers", type=int,   default=4)
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    for d in [CHECKPOINT_DIR, SUBMISSION_DIR, FEATURE_DIR]:
        os.makedirs(d, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── 1. Load + transform training data ────────────────────────────────────
    train_raw, _ = load_openadmet(cache_dir=DATASET_DIR)
    train_raw = forward_transform(train_raw, cols=LABEL_COLS)

    train_df, val_df = train_test_split(
        train_raw, test_size=args.val_split, random_state=args.seed
    )
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    logger.info("Split: %d train / %d val (official test set withheld)",
                len(train_df), len(val_df))

    # ── 2. Build data module (computes + caches ChemBERTa embeddings) ─────────
    dm = CageFusionDataModule.from_dataframes(
        train_df=train_df,
        val_df=val_df,
        label_cols=LABEL_COLS,
        sequence_encoder_checkpoint=SEQ_CHECKPOINT,
        cache_dir=FEATURE_DIR,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Infer embedding dim from first batch
    sample_batch = next(iter(dm.train_loader))
    emb_dim = sample_batch[1].shape[-1]   # token_embs last dim
    logger.info("ChemBERTa embedding dim: %d", emb_dim)

    # ── 3. Build model ────────────────────────────────────────────────────────
    model = ChemBERTaFFN(
        emb_dim=emb_dim,
        hidden_dim=args.hidden_dim,
        n_tasks=len(LABEL_COLS),
        dropout=args.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())

    from rich.panel import Panel
    from rich.table import Table
    from cage_fusion.utils.logging import console

    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold cyan")
    t.add_column()
    t.add_row("[bold]Sequence Encoder[/bold]", "")
    t.add_row("  Checkpoint", f"[magenta]{SEQ_CHECKPOINT}[/magenta]")
    t.add_row("  embedding_dim", str(emb_dim))
    t.add_row("  Mode", "frozen pre-computed embeddings → mean-pool → MLP")
    t.add_row("", "")
    t.add_row("[bold]Graph Encoder[/bold]", "[dim]disabled[/dim]")
    t.add_row("[bold]Aux features[/bold]",  "[dim]disabled[/dim]")
    t.add_row("", "")
    t.add_row("[bold]Total parameters[/bold]",
              f"[bold green]{total_params:,}[/bold green]")
    console.print(Panel(t, title="[bold blue]ChemBERTa Baseline — Initialised[/bold blue]",
                        border_style="blue", padding=(1, 2)))

    # ── 4. Train with early stopping on val loss ──────────────────────────────
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_val_loss  = float("inf")
    best_state     = None
    patience_count = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = _run_epoch(model, dm.train_loader, device, optimizer)
        val_loss,   _, _ = _run_epoch(model, dm.val_loader,   device)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss  = val_loss
            best_state     = copy.deepcopy(model.state_dict())
            patience_count = 0
            torch.save(best_state, os.path.join(CHECKPOINT_DIR, "best_model.pt"))
        else:
            patience_count += 1

        marker = " *" if improved else ""
        logger.info("Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f%s",
                    epoch, args.epochs, train_loss, val_loss, marker)

        if patience_count >= args.patience:
            logger.info("Early stopping at epoch %d (patience=%d)", epoch, args.patience)
            break

    # ── 5. Evaluate on official test set ──────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()

    _, test_df_raw = load_openadmet(cache_dir=DATASET_DIR)
    mol_names = test_df_raw.get("Molecule_Name", pd.Series(range(len(test_df_raw)))).tolist()

    test_df = forward_transform(test_df_raw.copy(), cols=LABEL_COLS)

    # Write temp CSV so CageFusionDataModule.for_inference can read it
    tmp = tempfile.NamedTemporaryFile(
        suffix=".csv", delete=False, dir=DATASET_DIR
    )
    test_df.to_csv(tmp.name, index=False)

    test_dm = CageFusionDataModule.for_inference(
        csv_path=tmp.name,
        label_cols=LABEL_COLS,
        sequence_encoder_checkpoint=SEQ_CHECKPOINT,
        cache_dir=os.path.join(FEATURE_DIR, "test"),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # ── 6. Inference ──────────────────────────────────────────────────────────
    _, preds_log, labels_log = _run_epoch(model, test_dm.test_loader, device)

    # ── 7. Compute MA-RAE ─────────────────────────────────────────────────────
    results = compute_marae(labels_log, preds_log, label_names=LABEL_COLS)

    print("\n" + "=" * 60)
    print("  ChemBERTa-only Baseline — OpenADMET ExpansionRx")
    print("=" * 60)
    print_report(results, leaderboard_top=LEADERBOARD_TOP1)
    print("=" * 60 + "\n")

    # ── 8. Save evaluation report ─────────────────────────────────────────────
    report_rows = []
    for name, m in results["per_endpoint"].items():
        report_rows.append({"endpoint": name, **m})
    report_df = pd.DataFrame(report_rows)
    report_df.loc[len(report_df)] = {
        "endpoint": "MA-RAE", "n": "", "mae": "", "rae": results["ma_rae"],
        "r2": "", "spearman": "", "kendall": "",
    }
    report_df.to_csv(os.path.join(SUBMISSION_DIR, "evaluation_report.csv"), index=False)

    # ── 9. Save submission CSV (original units) ───────────────────────────────
    preds_orig = inverse_transform(preds_log, cols=LABEL_COLS)
    sub_df = pd.DataFrame({"Molecule_Name": mol_names})
    for i, col in enumerate(LABEL_COLS):
        sub_df[col] = preds_orig[:, i]
    sub_df.to_csv(os.path.join(SUBMISSION_DIR, "submission.csv"), index=False)

    logger.info("Submission saved to %s", SUBMISSION_DIR)


if __name__ == "__main__":
    main()
