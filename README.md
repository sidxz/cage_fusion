# CAGE-Fusion  
**Deep Learning for Assay Nuisance Compound Detection Using a Gated Co-Attention Graph Embedding Model (CAGE-Fusion)**

CAGE-Fusion is a **general-purpose deep learning framework** for molecular property prediction that integrates **graph-based**, **sequence-based**, and **descriptor-based** molecular representations through a **gated co-attention mechanism**.

The architecture is designed to enable **bidirectional information exchange** between molecular graphs and SMILES sequences, producing chemically coherent representations that are both **highly predictive** and **interpretable**. While CAGE-Fusion is applicable to a wide range of molecular clasification tasks, it is demonstrated here through a comprehensive **assay nuisance compound detection** case study.


> 
> **Journal of Cheminformatics:** [https://link.springer.com/article/10.1186/s13321-026-01207-4](https://link.springer.com/article/10.1186/s13321-026-01207-4)
> 
> **Datasets:** https://zenodo.org/records/17118024
> 
> **Model Weights:** https://files.orca-03.biobio.tamu.edu/model-weights/cage-fusion/nuisance/
> 
> **Inference Web Server:** https://studio.orca-03.biobio.tamu.edu/

---

## Key Contributions

- **Multimodal molecular learning framework** combining:
  - Molecular graphs (D-MPNN)
  - SMILES sequences (Transformer / ChemBERTa)
  - Optional physicochemical descriptors (RDKit)
- **Gated co-attention mechanism** enabling iterative cross-modal refinement
- **Interpretable attention maps** highlighting chemically relevant substructures
- **Production-ready deployment** via Docker and FastAPI


---

## Assay Nuisance Compound Detection

CAGE-Fusion is applied to the detection of **assay nuisance compounds**—molecules that generate misleading signals in biochemical or cell-based assays.

### Supported Nuisance Classes
- **Aggregators**
- **Luciferase inhibitors**
- **Reactive compounds**
- **Promiscuous / frequent hitters**
---

## Inference Web Page

A public inference page ships as its own container (`ui/`): nginx serving `ui/index.html`,
with the page's three API routes proxied to this service. The model service itself serves no
page — it is shared with other clients that have no use for one. Built for a research preview:

- a SMILES box (one structure per line, an optional `ID, SMILES` prefix), or a **CSV / TSV /
  Excel** upload of up to 1,000 rows, with the SMILES and ID columns detected and correctable;
- a single structure returns the four class probabilities with their per-class decision
  thresholds and the model's overall attention map, plus the atom-graph and functional-group
  component maps;
- a batch returns a table of probabilities, per-class labels and an overall **Nuisance** label
  (positive when any class is positive), and a CSV download that keeps every input column.

Compound IDs are optional everywhere and are carried through to the results, including rows
whose SMILES could not be parsed.

Routes (under `API_CONTROLLER_NAME`, `cage-fusion-api` by default):

| Route | Purpose |
|---|---|
| `GET /{controller}/health` | readiness, tasks, per-class thresholds, limits |
| `POST /{controller}/parse` | read an uploaded table, guess its SMILES and ID columns |
| `POST /{controller}/predict` | predictions, with attention maps on request |

Limits are enforced server-side: 1,000 structures and 16 MB per request, 600 characters per
SMILES, and attention maps for at most `MAX_ATTENTION_ITEMS` (10) structures at a time.

Build the page container from the repository root:

```bash
docker build -f ui/Dockerfile -t cage-fusion-ui .
```

GitHub Actions (`.github/workflows/publish-ui.yml`) smoke-tests it without a model and
publishes it to `ghcr.io/sidxz/cage-fusion-ui` (`:latest` and `:sha-<commit>`) on every push
to `main` that touches `ui/`. The model service image is published the same way, by
`.github/workflows/publish-model.yml`, to `ghcr.io/sidxz/cage-fusion`. Its PyTorch is pinned to
2.9.0 (CUDA 12.8) in `environment.yml` so that it runs on the GPU node's driver.

Test the service's routes without a GPU or model (needs `fastapi`, `pandas`, `python-calamine`):

```bash
python cage_fusion/tests/test_web.py
```

---

## Inference API Deployment (Docker)

CAGE-Fusion can be deployed as a **FastAPI-based inference service** using Docker.

### Example `docker-compose.yml`

To serve the CAGE-Fusion model as an inference API, use the provided `docker-compose.yml`.

### Example `docker-compose.yml`
```yaml
services:
  cage_fusion_nuisance_api:
    build: .
    volumes:
      - ./checkpoints:/checkpoints
      - ./logs:/logs
      - ./pred_results:/pred_results
    ports:
      - "10002:10002"
    environment:
      CHECKPOINT_DIR: /checkpoints/nuisance-pred
      CAGE_FUSION_LOG_DIR: /logs
      PRED_RES_ROOT_DIR: /pred_results
      MODEL_NAME: DeepChem-ChemBERTa-77M-MTR-CoAttn-1-cross-aux-fgprompt
      MODEL_FILE: latest_checkpoint.pt
      BATCH_SIZE: "24"

```

### Running the API
```bash
docker compose up --build -d
```

FastAPI service runs at:

```
http://localhost:10002/docs
```

---

## Entrypoint Script

The container uses a startup script that:
- Verifies GPU availability
- Caches Hugging Face transformer models
- Validates local checkpoints
- Switches transformers to offline mode
- Launches the FastAPI service with Uvicorn


---

## Environment Variables

| Variable | Description | Default |
|-----------|-------------|----------|
| `CHECKPOINT_DIR` | Path to model checkpoint directory | `/checkpoints/nuisance-pred` |
| `MODEL_NAME` | Name of the checkpoint subdirectory | `DeepChem-ChemBERTa-77M-MTR-CoAttn-1-cross-aux-fgprompt` |
| `MODEL_FILE` | Model checkpoint filename | `latest_checkpoint.pt` |
| `PORT` | API port | `10002` |
| `WORKERS` | Number of Uvicorn workers | `1` |


---

## Requirements

- Docker with GPU support (optional)
- Mounted model checkpoint under `/checkpoints/nuisance-pred`


## License

This project is distributed for **academic and non-commercial use** only.  
See the `LICENSE` file for terms.

---


