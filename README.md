# Probabilistic DAG Runtime Prediction

**A Real-Time Systems course project at Sharif University of Technology**  
Project team: Armin Mahmudi Nezhad; Aryan Ansari

This project predicts execution-time quantiles for selected nodes in directed acyclic graphs (DAGs), using graph structure, hardware settings and runtime context. It then examines empirical coverage, larger-graph generalization, criticality-specific calibration and schedule feasibility under alternative predicted costs.

All execution-time targets come from a **synthetic simulator**. The project is a documented experimental study; its results are not measurements from physical hardware.

## Project contributions

**Armin Mahmudi Nezhad** constructed the complete synthetic dataset pipeline around the external [DAGGEN task-graph generator](https://github.com/frs69wq/daggen). His work included investigating and calculating plausible workload parameters, defining graph/task attributes and execution contexts, and constructing the simulator-based runtime records. Designing varied, internally consistent synthetic workloads was a substantial part of the project. Realistic workload behavior was a design objective; no validated distribution match to a measured real-world dataset is claimed.

Armin designed the complete project-specific predictor architecture, selected which features enter the GNN and which enter after graph encoding, implemented the bidirectional edge-aware attention mechanism, and implemented late context fusion and the ordered quantile head. The head predicts a Q50 base and cumulative positive increments for Q90/Q95/Q99, so a separate quantile-crossing penalty is unnecessary. **Pinball loss remains the quantile-training objective.**

**Aryan Ansari** implemented the calibration code.

## Workflow and notation

- **Dataset construction:** generate task graphs with DAGGEN, define synthetic workload/hardware/context parameters, produce runtime records and assign graph-level splits.
- **Phase 1:** engineer inputs, implement/train the GNN predictor, select the validation checkpoint and evaluate test-ID; save weights, configuration, preprocessing and the feature contract.
- **Phase 2:** reuse the main predictor for HI/LO calibration, ID/OOD diagnostics, input probes, adaptive correction and predicted scheduling feasibility. Baseline comparisons use separate reduced-budget training runs.

**ID** means *in-distribution*: unseen graphs in the training-size regime. **OOD** means *out-of-distribution*: here, larger graphs (515-997 nodes). **i.i.d.** means *independent and identically distributed*, a statistical assumption that is distinct from ID; records within a DAG are dependent. `graph_id` and `sample_id` are identifiers.

**z_t** is the seven-component dynamic-state vector: `cpu_utilization`, `ready_queue_length`, `active_core_count`, `memory_active_tasks`, `bus_utilization`, `thermal_pressure`, and `release_jitter_us`. It is concatenated after graph encoding with the target-node embedding and hardware/DVFS inputs. Its subscript labels a record's execution context, not a measured chronological stream.

The GNN receives **9 node features** (`compute_cycles`, `memory_bytes`, `input_size_bytes`, `in_degree`, `out_degree`, `operation_type`, `criticality`, `topo_level`, `reverse_topo_level`) and **1 edge feature** (`data_bytes`). Late fusion receives **10 context fields**: `core_type`, `frequency_ghz`, `voltage_v`, and the seven z_t components. The report lists their meanings, preprocessing and routing; the exact ordering is in the [feature contract](models/phase1/preprocessing/feature_contract.json).

## Start with the report

- **[English course report (PDF)](REPORT.pdf)** - experimental design, figures, results and interpretation.
- [Report in Markdown](REPORT.md) - the same content, readable on GitHub.
- [Browser version](report/research_report.html) - open locally for a readable HTML layout.
- [Numerical audit](report/validation/checks.json) - consistency checks on saved outputs.


## What was evaluated?

| Stage | Design | Evidence |
| --- | --- | --- |
| Runtime prediction | Bidirectional edge-aware GNN; Q50/Q90/Q95/Q99 heads | Saved predictions and pinball/point-error metrics |
| Generalization | 50 ID DAGs versus 50 larger OOD DAGs | Pooled and subgroup error/coverage |
| Calibration | Q95 plus a constant correction for HI and LO criticality | Observed coverage and bound inflation |
| Stress probes | Tail-load subsets and feature overrides | Target-backed errors or descriptive prediction changes, as applicable |
| Adaptive correction | Past-only expanding history, in graph-ID order | Retrospective coverage-budget tradeoff |
| Scheduling costs | Two list policies, four processors, one DAG at a time | **Predicted** deadline misses and tardiness |

## Main results

Each test split contains **50 DAGs and 2,100 records**. Lower error is better; coverage must be interpreted relative to its nominal target.

| Metric | Test-ID | Larger-graph test-OOD |
| --- | ---: | ---: |
| Q50 MAE | 10.91 ms | 16.65 ms |
| Q50 RMSE | 17.46 ms | 32.77 ms |
| Q50 MAPE | 4.62% | 6.02% |
| Raw Q95 coverage (nominal 95%) | 99.00% | 95.38% |
| Calibrated HI coverage (target 99%) | 100.00% | 97.90% |
| Calibrated LO coverage (target 95%) | 98.57% | 95.14% |

![Saved Q50 predictions on ID and OOD graphs](report/figures/02_predictions.png)

The predictor has low average percentage error on this simulator and higher error on larger graphs. Upper quantiles are conservative on ID data. Calibration improves OOD HI coverage, but does not reach its 99% target.

## How to read the comparisons

- **Baselines:** recorded MAEs are 68.70 ms (MLP), 45.72 ms (GNN mean), 47.89 ms (GNN mean without dynamic state) and 10.91 ms (main Q50 predictor). Baselines use 150 training DAGs and 8 epochs; the main model uses 400 DAGs and a 103-epoch run. These are exploratory run comparisons, not a controlled attribution of gains.
- **Scheduling:** the reported 84% / 96% / 98% miss rates use Q50 / Q95 / calibrated costs to both plan and calculate completion times. They are predicted feasibility outcomes, not observed deadline misses in an independent execution replay.
- **Calibration:** the base-head choice used pre-existing ID-test results. Records repeat within DAGs, and OOD graphs differ from calibration graphs. The report presents empirical coverage, without asserting an established safety guarantee.
- **Adaptive analysis:** historical files use “sliding_window”; the implementation actually retains all prior residuals, so it is described as **expanding history**.

## Inspect the evidence without rerunning experiments

The results, checkpoints and report figures are already included. To restore the exact supplied dataset:

```bash
python3 scripts/prepare_data.py
```

This only extracts and verifies `data/archives/dag_runtime_dataset_25k.tar.gz`. It does not generate data or run a model. The archive is approximately **29.8 MB**, expands to approximately **148.6 MB**, and contains 600 DAGs, their features and simulator parameters, and all 25,200 records. Existing dataset files are verified rather than overwritten.

To check the saved summary arithmetic:

```bash
python3 scripts/audit_saved_results.py
```

Both commands use the Python standard library. The audit checks point metrics, pinball loss, coverage, baseline predictions, predicted scheduling summaries and adaptive results. It does not test model inference or statistical guarantees.

## Rebuild only the report and figures

```bash
python3 -m pip install -r requirements-report.txt
python3 scripts/audit_saved_results.py
python3 scripts/build_report_figures.py
python3 scripts/build_research_report.py
```

These commands consume saved outputs only. The PDF, HTML and Markdown share their editorial source in `report/content.py`. Each of the nine report figures is supplied as PNG and vector PDF. Original plots remain under `results/` as historical artifacts.

## Experimental workflow

The original notebooks and scripts are retained for inspection:

1. `notebooks/01_generate_execution_time_dataset_25k.ipynb` generates runtime records **from existing DAGs**. See [data instructions](data/README.md) for its source and destination paths. The original DAG-generation program is not supplied, but the exact source graphs are included in the archive.
2. `notebooks/02_train_gnn_quantile_predictor.ipynb` contains model construction, training and the original Phase 1 outputs.
3. `notebooks/03_phase2_calibration_scheduling.ipynb` and `scripts/run_phase2_*.py` contain the original Phase 2 analyses.

A fresh experimental run requires `requirements.txt` and may overwrite model/result artifacts. **Known implementation limitation:** loading the extracted Phase 1 module during Phase 2 refits training preprocessing and writes configuration/preprocessing files. A pure load-only inference path remains an implementation improvement.

## Repository map

```text
REPORT.pdf / .md       English course report
README.md                    Reviewer entry point
report/                      Shared report source, HTML, figures and audit outputs
data/archives/               Exact dataset archive and SHA-256 manifest
models/                      Recorded weights, preprocessing and calibration state
notebooks/                   Original experimental notebooks and outputs
results/                     Original predictions, tables and plots
src/                         Original experimental implementation
scripts/                     Original experiments plus presentation/verification tools
docs/archive/                Superseded reports, retained for provenance
```

The report distinguishes observed simulator results, descriptive input probes and predicted schedule calculations, and records the limitations and proposed follow-up experiments explicitly.
