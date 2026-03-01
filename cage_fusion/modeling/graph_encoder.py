"""
cage_fusion/modeling/graph_encoder.py
======================================
Self-contained D-MPNN molecular graph encoder.

The :class:`MolGraphEncoder` wraps ChemProp's ``BondMessagePassing`` +
``MeanAggregation`` into a single ``nn.Module`` so the rest of the model does
not depend on ChemProp internals directly.

Typical usage::

    from cage_fusion.modeling.graph_encoder import MolGraphEncoder
    from cage_fusion.configuration import CageFusionConfig

    cfg = CageFusionConfig(graph_dim=300)
    encoder = MolGraphEncoder(cfg)

    atom_features, graph_repr = encoder(bmg)
    # atom_features : [total_atoms, graph_dim]
    # graph_repr    : [batch_size,  graph_dim]
"""

from __future__ import annotations

import logging
import os
from typing import Tuple

import torch
import torch.nn as nn
from chemprop.nn.agg import MeanAggregation
from chemprop.nn.message_passing import BondMessagePassing
from chemprop.nn.predictors import BinaryClassificationFFN
from chemprop.models.model import MPNN

from cage_fusion.configuration.configuration_cage import CageFusionConfig

logger = logging.getLogger(__name__)


class MolGraphEncoder(nn.Module):
    """
    Molecular graph encoder based on ChemProp's D-MPNN architecture.

    Runs bond-message-passing over a :class:`~chemprop.data.BatchMolGraph`,
    then mean-pools atom features to produce a fixed-size molecule-level
    representation.

    Args:
        config: A :class:`~cage_fusion.configuration.CageFusionConfig` instance.
            The ``graph_dim``, ``num_labels`` fields are used to set up the
            underlying MPNN.

    Inputs:
        bmg: A :class:`~chemprop.data.BatchMolGraph` batch.

    Returns:
        A 2-tuple ``(atom_features, graph_repr)`` where:

        - ``atom_features``: ``[total_atoms, graph_dim]`` — per-atom hidden states
          after message passing. Used by attention layers.
        - ``graph_repr``: ``[batch_size, graph_dim]`` — mean-pooled molecule
          representations.

    Example::

        encoder = MolGraphEncoder(config)
        atom_features, graph_repr = encoder(bmg)
        print(atom_features.shape)   # [N_atoms, 300]
        print(graph_repr.shape)      # [B, 300]
    """

    def __init__(self, config: CageFusionConfig) -> None:
        super().__init__()
        self.config = config

        # A minimal FFN predictor is required by ChemProp's MPNN constructor
        # but is never used in our forward pass — we extract internal features directly.
        _dummy_predictor = BinaryClassificationFFN(
            input_dim=config.graph_dim,
            n_tasks=config.num_labels,
            hidden_dim=128,
            n_layers=1,
            dropout=0.1,
            activation="ReLU",
        )
        self._mpnn = MPNN(
            message_passing=BondMessagePassing(d_h=config.graph_dim),
            agg=MeanAggregation(),
            predictor=_dummy_predictor,
        )
        self._agg = MeanAggregation()

        # Populated by _load_graph_foundation; consumed by modeling_cage for the init panel.
        self._graph_foundation_stats: dict = {}

        if config.graph_encoder_checkpoint is not None:
            self._load_graph_foundation(config.graph_encoder_checkpoint)
        else:
            self._graph_foundation_stats = {"checkpoint": None, "loaded": 0, "total": 0,
                                            "missing": 0, "shape_skipped": 0}

    # ------------------------------------------------------------------
    # Foundation loading
    # ------------------------------------------------------------------

    def _load_graph_foundation(self, path_or_name: str) -> None:
        """Load message-passing weights from a pretrained ChemProp MPNN checkpoint.

        Only ``message_passing.*`` weights are transferred.  The predictor head
        in the foundation is discarded.  Keys with incompatible shapes are
        skipped with a warning.

        Args:
            path_or_name: Local ``.pt`` file, a directory containing
                ``graph_encoder.pt`` or ``model.pt``, or a HuggingFace repo ID.
        """
        ckpt_path = self._resolve_graph_checkpoint(path_or_name)
        logger.info("Loading graph encoder foundation from '%s'", ckpt_path)

        # Load the checkpoint — detect format from content
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        if isinstance(raw, dict) and "hyper_parameters" in raw and "state_dict" in raw:
            # CheMeleon format: {"hyper_parameters": {...}, "state_dict": {weights}}
            # Note: hyper_parameters may store output head size (e.g. 2048 Mordred
            # descriptors) under keys like "d_h", not the BondMessagePassing hidden dim.
            # Shape-based filtering below handles any real dimension mismatches.
            mp_state = raw["state_dict"]
        elif isinstance(raw, dict) and any(k.startswith("message_passing.") for k in raw):
            # Full ChemProp MPNN state_dict — strip prefix
            mp_state = {
                k.removeprefix("message_passing."): v
                for k, v in raw.items()
                if k.startswith("message_passing.")
            }
        else:
            # Try loading as a full ChemProp MPNN saved via save_model()
            try:
                from chemprop.models import load_model as cp_load_model
                foundation: MPNN = cp_load_model(ckpt_path)
                mp_state = {
                    k.removeprefix("message_passing."): v
                    for k, v in foundation.state_dict().items()
                    if k.startswith("message_passing.")
                }
            except Exception:
                mp_state = raw  # bare message_passing state_dict

        if not mp_state:
            logger.warning(
                "No message_passing keys found in '%s' — graph encoder "
                "remains randomly initialised.", ckpt_path
            )
            return

        # Filter shape-incompatible keys before loading
        our_sd = self._mpnn.message_passing.state_dict()
        shape_skipped = [k for k, v in mp_state.items()
                         if k in our_sd and v.shape != our_sd[k].shape]
        if shape_skipped:
            logger.warning("Shape mismatch — skipping %d keys: %s", len(shape_skipped), shape_skipped)

        compatible = {k: v for k, v in mp_state.items() if k not in shape_skipped}
        missing, unexpected = self._mpnn.message_passing.load_state_dict(compatible, strict=False)

        loaded = len(compatible)
        total  = len(our_sd)
        logger.info(
            "Graph foundation loaded: %d/%d message_passing keys transferred "
            "(%d missing, %d unexpected, %d shape-skipped).",
            loaded, total, len(missing), len(unexpected), len(shape_skipped),
        )
        self._graph_foundation_stats = {
            "checkpoint": path_or_name,
            "loaded": loaded,
            "total": total,
            "missing": len(missing),
            "shape_skipped": len(shape_skipped),
        }

    @staticmethod
    def _resolve_graph_checkpoint(path_or_name: str) -> str:
        """Resolve *path_or_name* to a local ``.pt`` file path.

        Resolution order:
        1. Named foundation — ``"chemeleon"`` downloads from Zenodo and caches.
        2. Exact file path.
        3. Directory — looks for ``graph_encoder.pt`` then ``model.pt``.
        4. HuggingFace Hub repo ID — downloads ``model.pt``.
        """
        # ── Named foundations ─────────────────────────────────────────────────
        if path_or_name.lower() == "chemeleon":
            import urllib.request
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "cage_fusion", "foundations")
            os.makedirs(cache_dir, exist_ok=True)
            local_path = os.path.join(cache_dir, "chemeleon_mp.pt")
            if not os.path.isfile(local_path):
                url = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"
                logger.info("Downloading CheMeleon from %s → %s", url, local_path)
                urllib.request.urlretrieve(url, local_path)
                logger.info("CheMeleon downloaded and cached at %s", local_path)
            else:
                logger.info("Using cached CheMeleon at %s", local_path)
            return local_path

        # ── Local file ────────────────────────────────────────────────────────
        if os.path.isfile(path_or_name):
            return path_or_name

        # ── Local directory ───────────────────────────────────────────────────
        if os.path.isdir(path_or_name):
            for candidate in ("graph_encoder.pt", "model.pt"):
                p = os.path.join(path_or_name, candidate)
                if os.path.isfile(p):
                    return p
            raise FileNotFoundError(
                f"Directory '{path_or_name}' contains neither "
                f"'graph_encoder.pt' nor 'model.pt'."
            )

        # ── HuggingFace Hub repo ID ───────────────────────────────────────────
        from huggingface_hub import hf_hub_download
        for filename in ("model.pt", "graph_encoder.pt"):
            try:
                return hf_hub_download(repo_id=path_or_name, filename=filename)
            except Exception:
                continue
        raise FileNotFoundError(
            f"Could not resolve graph_encoder_checkpoint '{path_or_name}' "
            f"as a named foundation, local file, directory, or HuggingFace Hub repo."
        )

    def forward(self, bmg) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a batch of molecules.

        Args:
            bmg: :class:`~chemprop.data.BatchMolGraph` on the correct device.

        Returns:
            Tuple of:
            - ``atom_features``: ``[total_atoms, graph_dim]``
            - ``graph_repr``   : ``[batch_size,  graph_dim]``
        """
        atom_features = self._mpnn.message_passing(bmg)        # [N, D]
        graph_repr = self._agg(atom_features, bmg.batch)       # [B, D]
        return atom_features, graph_repr
