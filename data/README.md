# Synthetic DAG Runtime Dataset

Armin Mahmudi Nezhad designed and constructed the synthetic dataset pipeline using the external [DAGGEN](https://github.com/frs69wq/daggen) task-graph generator. His work covered workload-parameter investigation/calculation, graph/task attributes, hardware and dynamic-state contexts, and simulator-based execution records. The supplied runtime notebook consumes existing graph structures; the original graph-generation driver is not included. The exact source graphs are included in the archive.

The exact dataset is bundled as `archives/dag_runtime_dataset_25k.tar.gz` (approximately 29.8 MB compressed, 148.6 MB uncompressed). It contains 2,412 files: 600 DAGs, node/edge features, simulator parameters, metadata, hardware settings and 25,200 runtime records. `all_records.csv` repeats the records held in the individual split files; it is not additional data.

From the repository root:

```bash
python3 scripts/prepare_data.py
```

This extracts to `data/dag_runtime_dataset_25k/`, the location expected by training and Phase 2 code. It verifies the archive and every extracted file against SHA-256 checksums. Existing files are verified and never overwritten. No model or simulator is run. For a different inspection location:

```bash
python3 scripts/prepare_data.py --destination /your/path/dag_runtime_dataset_25k
```

## Optional runtime-data regeneration

The original notebook `01_generate_execution_time_dataset_25k.ipynb` starts from existing source DAGs and a manifest. Its original `~/dag_dataset/` path is not a self-contained download/generation step. Restore the archive first; its `graphs/` directory contains the exact required source graphs, and `metadata/source_all_graphs_manifest.csv` lists them.

If choosing to rerun that notebook later, set its initial paths to:

```python
PROJECT_ROOT = Path('/absolute/path/to/this/repository')
SOURCE_ROOT = PROJECT_ROOT / 'data/dag_runtime_dataset_25k'
SOURCE_MANIFEST = SOURCE_ROOT / 'metadata/source_all_graphs_manifest.csv'
DEST_ROOT = PROJECT_ROOT / 'data/dag_runtime_dataset_25k_regenerated'
```

The distinct destination protects the recorded dataset. The manifest's `file_path` entries resolve under `SOURCE_ROOT`. Its historical `source_pool_path` values are provenance metadata, not additional inputs consumed by this notebook. Restore the archive to access the dataset used by the experiments.

The original DAG-generation program is not included. The source graphs, their generation metadata and recorded hashes are included; all 600 graph hashes matched the manifest during inspection.
