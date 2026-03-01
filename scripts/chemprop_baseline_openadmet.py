#!/usr/bin/env python
"""
scripts/chemprop_baseline_openadmet.py
=======================================
ChemProp v2 D-MPNN + CheMeleon baseline for the OpenADMET ExpansionRx benchmark.

CheMeleon pretrained weights are loaded into BondMessagePassing by default.
Pass --no-chemeleon to run a vanilla randomly-initialised D-MPNN instead.

Usage
-----
    # ChemProp + CheMeleon (default):
    uv run python scripts/chemprop_baseline_openadmet.py

    # Vanilla ChemProp (no pretrained weights):
    uv run python scripts/chemprop_baseline_openadmet.py --no-chemeleon

    # Custom options:
    uv run python scripts/chemprop_baseline_openadmet.py \\
        --epochs 100 --depth 3 --hidden-size 2048 --bf16

Output (all under /data-1/chemprop-admet/)
------------------------------------------
    checkpoints/best_model.pt
    submissions/
        evaluation_report.csv
        submission.csv           (original units)
"""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import pandas as pd
import torch
import lightning as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from rdkit import Chem
from sklearn.model_selection import train_test_split

from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
from chemprop.models import MPNN
from chemprop.nn import BondMessagePassing, MeanAggregation, RegressionFFN

from cage_fusion.benchmarks.openadmet.data_loader import load_openadmet, OPENADMET_LABEL_COLS
from cage_fusion.benchmarks.openadmet.preprocessing import forward_transform, inverse_transform
from cage_fusion.benchmarks.openadmet.marae import compute_marae, print_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chemprop_baseline")

ROOT           = "/data-1/chemprop-admet"
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
SUBMISSION_DIR = os.path.join(ROOT, "submissions")
DATASET_DIR    = os.path.join(ROOT, "datasets")

LABEL_COLS       = OPENADMET_LABEL_COLS
LEADERBOARD_TOP1 = 0.5113


# ── CheMeleon weight loading ──────────────────────────────────────────────────

def _load_chemeleon_weights(mp: BondMessagePassing) -> tuple[int, int]:
    """Download (if needed) CheMeleon and load weights into BondMessagePassing.

    Reuses ``MolGraphEncoder._resolve_graph_checkpoint`` for caching logic.

    Returns:
        (keys_loaded, total_keys_in_module)
    """
    from cage_fusion.modeling.graph_encoder import MolGraphEncoder
    ckpt_path = MolGraphEncoder._resolve_graph_checkpoint("chemeleon")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # CheMeleon stores weights under "state_dict"; bare dicts are used as-is.
    mp_state = raw.get("state_dict", raw)
    our_sd = mp.state_dict()
    compatible = {
        k: v for k, v in mp_state.items()
        if k in our_sd and v.shape == our_sd[k].shape
    }
    mp.load_state_dict(compatible, strict=False)
    return len(compatible), len(our_sd)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_datapoints(df: pd.DataFrame) -> list[MoleculeDatapoint]:
    """Convert a DataFrame to a list of chemprop MoleculeDatapoints."""
    datapoints = []
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["SMILES"])
        if mol is None:
            logger.warning("Invalid SMILES skipped: %s", row["SMILES"])
            continue
        y = row[LABEL_COLS].to_numpy(dtype=float)   # NaN preserved
        datapoints.append(MoleculeDatapoint(mol=mol, y=y))
    return datapoints


def build_model(args) -> MPNN:
    mp  = BondMessagePassing(d_h=args.hidden_size, depth=args.depth, dropout=args.dropout)
    agg = MeanAggregation()
    ffn = RegressionFFN(
        n_tasks=len(LABEL_COLS),
        input_dim=args.hidden_size,
        hidden_dim=args.hidden_size,
        n_layers=args.ffn_layers,
        dropout=args.dropout,
    )
    return MPNN(
        message_passing=mp,
        agg=agg,
        predictor=ffn,
        init_lr=args.lr / 10,
        max_lr=args.lr,
        final_lr=args.lr / 100,
    )


def parse_args():
    p = argparse.ArgumentParser(description="ChemProp v2 + CheMeleon OpenADMET baseline")
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch-size",   type=int,   default=64)
    p.add_argument("--hidden-size",  type=int,   default=2048,
                   help="D-MPNN hidden dim. Default 2048 matches CheMeleon.")
    p.add_argument("--depth",        type=int,   default=3,
                   help="Number of message-passing steps.")
    p.add_argument("--ffn-layers",   type=int,   default=2,
                   help="Number of FFN layers after aggregation.")
    p.add_argument("--dropout",      type=float, default=0.0)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--patience",     type=int,   default=20,
                   help="Early stopping patience (epochs).")
    p.add_argument("--val-split",    type=float, default=0.15)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--num-workers",  type=int,   default=4)
    p.add_argument("--bf16",         action="store_true")
    p.add_argument("--no-chemeleon", action="store_true",
                   help="Skip CheMeleon weights; use random D-MPNN initialisation.")
    return p.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed)

    for d in [CHECKPOINT_DIR, SUBMISSION_DIR]:
        os.makedirs(d, exist_ok=True)

    # ── 1. Load training data only ────────────────────────────────────────────
    train_raw, _ = load_openadmet(cache_dir=DATASET_DIR)
    train_raw = forward_transform(train_raw, cols=LABEL_COLS)

    train_df, val_df = train_test_split(
        train_raw, test_size=args.val_split, random_state=args.seed
    )
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)

    logger.info("Split: %d train / %d val (official test set withheld)",
                len(train_df), len(val_df))

    # ── 2. Build dataloaders ──────────────────────────────────────────────────
    train_dl = build_dataloader(
        MoleculeDataset(_to_datapoints(train_df)),
        shuffle=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    val_dl = build_dataloader(
        MoleculeDataset(_to_datapoints(val_df)),
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # ── 3. Build model ────────────────────────────────────────────────────────
    model = build_model(args)

    # ── 4. Load CheMeleon foundation weights ──────────────────────────────────
    from rich.panel import Panel
    from rich.table import Table
    from cage_fusion.utils.logging import console

    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold cyan")
    t.add_column()

    if not args.no_chemeleon:
        loaded, total = _load_chemeleon_weights(model.message_passing)
        key_info = f"{loaded}/{total} keys"
        if loaded == total:
            key_info += "  [green]✓[/green]"
        t.add_row("[bold]Graph Encoder (D-MPNN)[/bold]", "")
        t.add_row("  Foundation", "[magenta]chemeleon[/magenta]")
        t.add_row("  Keys loaded", key_info)
    else:
        t.add_row("[bold]Graph Encoder (D-MPNN)[/bold]", "")
        t.add_row("  Foundation", "[yellow]none (random init)[/yellow]")

    t.add_row("", "")
    total_params = sum(p.numel() for p in model.parameters())
    t.add_row("[bold]Total parameters[/bold]",
              f"[bold green]{total_params:,}[/bold green]")

    console.print(Panel(t, title="[bold blue]ChemProp Baseline — Initialised[/bold blue]",
                        border_style="blue", padding=(1, 2)))

    # ── 5. Train ──────────────────────────────────────────────────────────────
    ckpt_callback = ModelCheckpoint(
        dirpath=CHECKPOINT_DIR,
        filename="best_model",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    early_stop = EarlyStopping(monitor="val_loss", patience=args.patience, mode="min")

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        precision="bf16-mixed" if args.bf16 else 32,
        callbacks=[ckpt_callback, early_stop],
        enable_progress_bar=True,
        log_every_n_steps=10,
        default_root_dir=ROOT,
    )
    trainer.fit(model, train_dl, val_dl)
    logger.info("Best checkpoint: %s", ckpt_callback.best_model_path)

    # ── 6. Load best model and run evaluation on test set ────────────────────
    best_model = MPNN.load_from_checkpoint(ckpt_callback.best_model_path)
    best_model.eval()

    _, test_df_raw = load_openadmet(cache_dir=DATASET_DIR)
    mol_names = test_df_raw.get("Molecule_Name", pd.Series(range(len(test_df_raw)))).tolist()

    test_df = forward_transform(test_df_raw.copy(), cols=LABEL_COLS)
    test_dl = build_dataloader(
        MoleculeDataset(_to_datapoints(test_df)),
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # ── 7. Inference ──────────────────────────────────────────────────────────
    preds_batches = trainer.predict(best_model, test_dl)
    preds_log = torch.cat(preds_batches, dim=0).numpy()            # (N, 9)

    labels_log = test_df[LABEL_COLS].to_numpy(dtype=float)         # (N, 9)

    # ── 8. Compute MA-RAE ─────────────────────────────────────────────────────
    results = compute_marae(labels_log, preds_log, label_names=LABEL_COLS)

    tag = "ChemProp v2 + CheMeleon" if not args.no_chemeleon else "ChemProp v2 (vanilla)"
    print("\n" + "=" * 60)
    print(f"  {tag} — OpenADMET ExpansionRx")
    print("=" * 60)
    print_report(results, leaderboard_top=LEADERBOARD_TOP1)
    print("=" * 60 + "\n")

    # ── 9. Save evaluation report ─────────────────────────────────────────────
    report_rows = []
    for name, m in results["per_endpoint"].items():
        report_rows.append({"endpoint": name, **m})
    report_df = pd.DataFrame(report_rows)
    report_df.loc[len(report_df)] = {
        "endpoint": "MA-RAE", "n": "", "mae": "", "rae": results["ma_rae"],
        "r2": "", "spearman": "", "kendall": "",
    }
    report_df.to_csv(os.path.join(SUBMISSION_DIR, "evaluation_report.csv"), index=False)

    # ── 10. Save submission CSV (original units) ───────────────────────────────
    preds_orig = inverse_transform(preds_log, cols=LABEL_COLS)
    sub_df = pd.DataFrame({"Molecule_Name": mol_names})
    for i, col in enumerate(LABEL_COLS):
        sub_df[col] = preds_orig[:, i]
    sub_df.to_csv(os.path.join(SUBMISSION_DIR, "submission.csv"), index=False)

    logger.info("Submission saved to %s", SUBMISSION_DIR)


if __name__ == "__main__":
    main()
