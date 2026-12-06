# Probabilistic Runtime Prediction for DAGs

Graph neural networks, quantile calibration and scheduling analysis

**Problem statement.** Can a graph neural network predict several quantiles of a task node's execution time from its DAG structure and hardware context, and how do those predictions behave when graph size or operating conditions change?

The study uses a synthetic execution-time simulator, graph-disjoint data splits and a bidirectional, edge-aware GNN. It evaluates point accuracy, quantile coverage, criticality-specific calibration, larger-graph generalization and the effect of assumed runtime costs on schedule feasibility calculations. Each result is linked to saved numerical artifacts.

| Recorded result | ID test | Larger-graph OOD test |
| --- | --- | --- |
| Q50 mean absolute error | 10.91 ms | 16.65 ms |
| Mean absolute percentage error | 4.62% | 6.02% |
| Raw Q95 empirical coverage | 99.00% | 95.38% |
| Calibrated coverage, pooled HI + LO | 99.29% | 96.52% |
| Evaluation sample | 50 DAGs / 2,100 records | 50 DAGs / 2,100 records |

**Summary of results.** The stored predictions have low average percentage error on this simulator and degrade on larger graphs. Upper quantiles over-cover on ID data. A fixed calibration correction improves OOD coverage for high-criticality records, but the resulting 97.90% remains below the 99% target. The pooled coverage above combines groups with different targets and has no single nominal target.

**Scope and limitations.** Unequal baseline training budgets prevent a clean attribution of gains to architecture or loss. Record dependence within DAGs limits a simple conformal guarantee argument. Scheduling outcomes use predicted costs, with no independent execution replay.

**Course:** Real-Time Systems, Sharif University of Technology.  
**Project team:** Armin Mahmudi Nezhad; Aryan Ansari.


<!-- page -->

## Project Workflow and Contributions

Dataset construction, predictor development and calibration

The project consists of a dataset-construction stage followed by two experimental phases. Dataset construction supplies the graphs, node/edge attributes, execution contexts and simulator targets used by both phases.

| Stage | Main operations | Outputs |
| --- | --- | --- |
| Dataset construction | Generate task graphs with DAGGEN; define workload and hardware parameters; compute synthetic execution records; assign graph-level splits. | 600 DAGs, 25,200 records, metadata and simulator configuration. |
| Phase 1: predictor development | Engineer model inputs; implement the bidirectional attention GNN and late context fusion; train the ordered quantile head; select a validation checkpoint; evaluate test-ID. | Predictor weights, feature contract, preprocessing statistics and initial prediction results. |
| Phase 2: calibration and evaluation | Reuse the Phase 1 predictor; fit HI/LO corrections on the calibration split; evaluate ID/OOD coverage, baseline runs, input probes, adaptive correction and predicted scheduling feasibility. | Calibration state, comparison tables and diagnostic/scheduling outputs. |

The Phase 1-to-Phase 2 interface consists of the model checkpoint, architecture configuration, feature contract and training-fitted preprocessing statistics. Calibration changes the upper bounds through group-specific corrections; it does not retrain the main predictor. The baseline comparisons involve separate reduced-budget training runs.

**Armin Mahmudi Nezhad - dataset construction.** Armin developed the complete synthetic dataset pipeline using the external DAGGEN task-graph generator. This included investigating and calculating workload parameters, designing graph/task attributes and runtime contexts, and constructing the simulator-based execution records. Dataset design was a substantial part of the project: the objective was to produce varied, internally consistent workloads with plausible computation, communication and hardware/load relationships. Similarity to real workloads was a design objective rather than a validated match to a measured real-world dataset.

**Armin Mahmudi Nezhad - predictor design and implementation.** Armin designed the complete project-specific neural architecture and feature-engineering strategy: which attributes enter the GNN, which hardware and dynamic-state variables enter after graph encoding, and how the representations are fused for prediction. He implemented the bidirectional, edge-aware attention mechanism and the ordered quantile-output parameterization, using a base prediction and cumulative positive increments to enforce non-crossing.

**Aryan Ansari - calibration implementation.** Aryan implemented the calibration code.

**External software.** DAGGEN is a third-party synthetic task-graph generator: [frs69wq/daggen](https://github.com/frs69wq/daggen). It supplies graph structures; the project-specific dataset design and execution-time generation pipeline are separate work.

**Evidence:** [notebooks/01_generate_execution_time_dataset_25k.ipynb](notebooks/01_generate_execution_time_dataset_25k.ipynb), [notebooks/02_train_gnn_quantile_predictor.ipynb](notebooks/02_train_gnn_quantile_predictor.ipynb), [src/phase2/conformal.py](src/phase2/conformal.py)


<!-- page -->

## Notation and Runtime Context

Distinguishing distribution labels, identifiers and dynamic state

| Term | Meaning in this project |
| --- | --- |
| DAG / GNN | Directed acyclic graph / graph neural network. A DAG describes task dependencies; the GNN encodes node attributes and those dependencies. |
| ID: in-distribution | Unseen test graphs from the same intended graph-size regime and generation setup as training. Test-ID has 51-487 nodes per graph; training has 51-497. Graph identities do not overlap. |
| OOD: out-of-distribution | A deliberately shifted test regime. Here the shift is larger graph size: 515-997 nodes per graph. It does not represent every possible application or hardware shift. |
| i.i.d. | Independent and identically distributed: observations are independent and follow the same probability distribution. This is a statistical assumption, not the meaning of ID. Shared DAGs, target nodes and generation context make an i.i.d. assumption across all execution records inappropriate. |
| graph_id / sample_id | Identifiers of a graph or an execution record. The suffix id here means identifier, not in-distribution. These identifiers are not predictive model inputs. |
| Q50 / Q90 / Q95 / Q99 | Predicted conditional quantiles at probabilities 0.50 / 0.90 / 0.95 / 0.99. They are quantiles, not four equally spaced quartiles. |
| HI / LO; DVFS | High/low task criticality; dynamic voltage and frequency scaling. Criticality determines the calibration target; DVFS specifies frequency and voltage. |

**Dynamic state z_t.** The symbol z_t denotes the seven-component execution-context vector below. The subscript t labels the operating context of a record; it does not establish a measured chronological time series. z_t is neither the target runtime nor the learned graph embedding.

| Component of z_t | Interpretation / raw unit |
| --- | --- |
| cpu_utilization | CPU utilization, unitless fraction |
| ready_queue_length | Number of tasks in the ready queue |
| active_core_count | Number of active processor cores |
| memory_active_tasks | Number of memory-active tasks |
| bus_utilization | Bus utilization, unitless fraction |
| thermal_pressure | Unitless simulator thermal-pressure indicator |
| release_jitter_us | Task-release jitter, microseconds |

The seven components are standardized using training-split statistics and concatenated after graph encoding. The GNN mean without z_t baseline sets the seven standardized z_t components to zero (their training means); it retains graph and hardware/DVFS inputs. It is not a model without all execution context.

**Evidence:** [models/phase1/preprocessing/feature_contract.json](models/phase1/preprocessing/feature_contract.json), [models/phase1/preprocessing/preprocessing_spec.json](models/phase1/preprocessing/preprocessing_spec.json), [src/phase2/baselines.py](src/phase2/baselines.py)


<!-- page -->

## Dataset and Experimental Design

A graph-level split with repeated node-context observations

Armin constructed the synthetic dataset using DAGGEN task-graph structures and the project-specific runtime-generation pipeline. The dataset contains **600 DAGs and 25,200 execution records**. Each DAG contributes six distinct target nodes and seven contexts per target. Node selection covers source-like, sink-like, middle, high-degree, communication-heavy and random roles; replacement roles fill overlaps without reusing a target node. This is a designed node sample, not uniform sampling of every node in each graph.

| Split | DAGs | Records | Observed nodes / DAG | Use |
| --- | --- | --- | --- | --- |
| Train | 400 | 16,800 | 51-497 | Weights and preprocessing |
| Validation | 50 | 2,100 | 65-498 | Checkpoint / learning rate |
| Calibration | 50 | 2,100 | 58-495 | HI / LO correction |
| Test-ID | 50 | 2,100 | 51-487 | Within training size range |
| Test-OOD | 50 | 2,100 | 515-997 | Larger graphs |

Graph identifiers are disjoint between splits. All 42 records from a graph remain in that graph's split. Task criticality is assigned at DAG level, with 25 HI and 25 LO DAGs in each 50-DAG split. Consequently, those splits contain 1,050 records per criticality group. Records sharing a DAG or target node are dependent; record count must not be interpreted as the number of independent graphs.

**Target construction.** The simulator sums compute, memory-transfer, incoming-communication and interference contributions, then adds load-dependent Gaussian noise and clips the result to a positive runtime. Core type and DVFS determine processing capacity and bandwidth. A shared latent load variable generates correlated CPU, bus, thermal, memory-pressure and queue-state features. Simulator coefficients and generation seeds are saved with the dataset.

**Model inputs.** Node features describe compute cycles, memory and incoming bytes, degree, operation type, criticality and forward/reverse topological levels. Edge features supply transferred bytes. The execution context includes core type, frequency, voltage and seven dynamic-state features. Simulator-only parameters, audit terms, target-selection identifiers and task deadlines are excluded from the model feature contract.

> DAGGEN supplies the source task-graph structures (https://github.com/frs69wq/daggen). The supplied archive contains the exact DAGs and runtime records used by the experiments. The runtime-generation notebook consumes those graphs; it does not recreate the original graph-generation process. Restore the archive to inspect or reuse the recorded experiment.

**Evidence:** [notebooks/01_generate_execution_time_dataset_25k.ipynb](notebooks/01_generate_execution_time_dataset_25k.ipynb), [models/phase1/preprocessing/feature_contract.json](models/phase1/preprocessing/feature_contract.json), [data/archives/dataset_manifest.json](data/archives/dataset_manifest.json)


<!-- page -->

## Feature Engineering and Quantile Outputs

Graph structure is encoded before hardware and runtime context are fused

| Model path | Exact input fields | Role |
| --- | --- | --- |
| GNN: node workload | compute_cycles; memory_bytes; input_size_bytes | Compute demand, memory footprint and aggregate incoming payload. |
| GNN: node topology | in_degree; out_degree; topo_level; reverse_topo_level | Dependency counts and forward/reverse topological position. |
| GNN: node categories | operation_type; criticality | Task operation class and HI/LO criticality. |
| GNN: edge attribute | data_bytes | Payload transferred along a dependency edge. |
| Late fusion: hardware | core_type; frequency_ghz; voltage_v | Processor category and DVFS operating point. |
| Late fusion: dynamic state | z_t: the seven components defined in the notation section | System-load and operating-context information. |

The feature contract therefore contains **9 node fields, 1 edge field and 10 context fields**. The ten context fields comprise one categorical core type, two numerical DVFS variables and seven numerical z_t components. Armin selected this split so the graph encoder captures task/dependency structure while hardware and instantaneous runtime context condition the final prediction through late fusion.

**Preprocessing.** Compute cycles, memory bytes, incoming bytes and edge data bytes use log1p followed by training-fitted standardization. Degree and topological fields, DVFS variables and z_t components are standardized. Node categories use fixed integer vocabularies; core type has a learned embedding in the fusion path. The target y_exec_us is standardized for training and transformed back to microseconds for evaluation. IDs, task deadlines and simulator-only latent/audit fields are excluded from the predictive feature contract.

> **Data flow:** node and edge features -> bidirectional attention GNN -> target-node embedding h_v. Then concat(h_v, core-type embedding, frequency, voltage, z_t) -> fusion MLP -> ordered quantile head.

**Ordered output design.** Armin implemented a head in which the first raw output predicts the standardized Q50 base. The other raw outputs determine positive increments, accumulated between successive quantiles:

| Output | Construction in standardized target space |
| --- | --- |
| Q50 | base |
| Q90 | Q50 + softplus(a_90) |
| Q95 | Q90 + softplus(a_95) |
| Q99 | Q95 + softplus(a_99) |

Positive increments guarantee Q50 <= Q90 <= Q95 <= Q99 without a separate crossing penalty. Pinball loss still learns the quantile levels; ordering alone does not guarantee calibration.

**Evidence:** [models/phase1/preprocessing/feature_contract.json](models/phase1/preprocessing/feature_contract.json), [models/phase1/preprocessing/preprocessing_spec.json](models/phase1/preprocessing/preprocessing_spec.json), [src/_extracted_phase1.py](src/_extracted_phase1.py)


<!-- page -->

## Model Architecture and Training

Architecture and training settings from the saved configuration

A node encoder feeds three bidirectional, edge-aware attention layers. The target node's embedding is fused with a core-type embedding and numerical execution context. The ordered head predicts Q50, Q90, Q95 and Q99 using the base-and-increment design described in the feature section. Positive softplus increments enforce their order: Q50 <= Q90 <= Q95 <= Q99. Zero quantile crossing follows from this construction and is not evidence that the quantiles are calibrated.

The training objective is mean pinball loss over the four quantiles; no separate crossing penalty is required. For residual u = y - q and quantile level t, the per-record loss is max(t*u, (t-1)*u). Targets are standardized using training statistics. The Q50 head serves as a median point prediction; empirical coverage is the fraction of targets at or below each predicted quantile.

| Configuration | Recorded value | Configuration | Recorded value |
| --- | --- | --- | --- |
| GNN layers / hidden size | 3 / 128 | Dropout | 0.10 |
| Attention / head hidden size | 64 / 128 | Initial learning rate | 0.001 |
| Maximum epochs / patience | 200 / 25 | Weight decay | 0.00001 |
| Completed / selected epoch | 103 / 78 | Seed | 20260807 |

![Figure 1. Recorded training and validation losses. Checkpoint selection uses the minimum validation loss, at epoch 78; early stopping ends the run at epoch 103. Losses are in standardized target units.](report/figures/01_training.png)

Figure 1. Recorded training and validation losses. Checkpoint selection uses the minimum validation loss, at epoch 78; early stopping ends the run at epoch 103. Losses are in standardized target units.

Training and validation losses generally decrease and then stabilize. Their late-epoch proximity is consistent with convergence in this run, but does not establish robustness across seeds. The saved training log reports an NVIDIA RTX 3050 Ti Laptop GPU. Training loss is measured during optimization, while validation uses evaluation mode, so their levels need not match exactly.

**Evidence:** [models/phase1/config/phase1_config.json](models/phase1/config/phase1_config.json), [results/phase1/history/training_history.csv](results/phase1/history/training_history.csv), [notebooks/02_train_gnn_quantile_predictor.ipynb](notebooks/02_train_gnn_quantile_predictor.ipynb)


<!-- page -->

## Prediction Accuracy

Same saved predictor, two graph-size regimes

| Metric | Test-ID | Test-OOD |
| --- | --- | --- |
| Q50 MAE (ms) | 10.91 | 16.65 |
| Q50 RMSE (ms) | 17.46 | 32.77 |
| Q50 MAPE (%) | 4.62 | 6.02 |
| Q50 signed bias: prediction - target (ms) | 0.16 | -0.67 |
| Mean four-quantile pinball loss (ms) | 2.58 | 4.52 |

![Figure 2. Saved Q50 predictions against simulator targets, with the same axis limits in both panels. Each panel contains 2,100 records from 50 DAGs. The dashed line marks exact prediction; no points are removed.](report/figures/02_predictions.png)

Figure 2. Saved Q50 predictions against simulator targets, with the same axis limits in both panels. Each panel contains 2,100 records from 50 DAGs. The dashed line marks exact prediction; no points are removed.

On ID data, Q50 has a mean absolute error of 10.91 ms. On larger OOD graphs, MAE rises by 52.6%, to 16.65 ms. RMSE increases more sharply than MAE, indicating greater influence of large errors in the OOD split. Near-zero pooled signed bias does not imply small errors for every subgroup.

These results describe recovery of this simulator's runtime function for the selected nodes and contexts. They do not measure performance on physical processors, unseen applications or a new simulator. All rows receive equal weight; because every DAG contributes 42 records, pooled additive averages also give each DAG equal total weight.

> Numerical checks reproduce these metrics from stored predictions. The checks do not reload the model checkpoint. No repeated-seed experiment or graph-level confidence interval is available, so differences are reported descriptively.

**Evidence:** [results/phase2/calibration/calibrated_test_id.csv](results/phase2/calibration/calibrated_test_id.csv), [results/phase2/calibration/calibrated_test_ood.csv](results/phase2/calibration/calibrated_test_ood.csv), [report/validation/verified_metrics.json](report/validation/verified_metrics.json)


<!-- page -->

## Quantile Coverage

High coverage alone is not accurate quantile estimation

| Quantile | Nominal coverage | ID coverage | OOD coverage |
| --- | --- | --- | --- |
| Q50 | 50% | 49.57% | 52.19% |
| Q90 | 90% | 96.76% | 93.33% |
| Q95 | 95% | 99.00% | 95.38% |
| Q99 | 99% | 100.00% | 98.00% |

![Figure 3. Empirical minus nominal coverage, in percentage points. Zero denotes the nominal target. Positive values mean over-coverage; negative values mean under-coverage. Each value summarizes one split, not a confidence interval.](report/figures/03_quantile_coverage.png)

Figure 3. Empirical minus nominal coverage, in percentage points. Zero denotes the nominal target. Positive values mean over-coverage; negative values mean under-coverage. Each value summarizes one split, not a confidence interval.

Q50 is near its nominal level in aggregate. The ID Q90 and Q95 heads cover 96.76% and 99.00% of records, respectively, above their 90% and 95% nominal levels. This is useful evidence of conservatism, not a calibration success to be claimed from coverage alone. ID Q99 covers all observed records, but that finite observation does not imply certainty on future inputs.

Under the larger-graph shift, Q95 coverage is 95.38%, while Q99 falls to 98.00%. Closer pooled coverage at Q95 can coexist with worse point error and subgroup under-coverage. The appropriate reading combines coverage with pinball loss, predicted-bound magnitude and subgroup diagnostics.

Quantile values are ordered on every saved ID and OOD record. The original violin plots summarize the distribution of predicted quantile values across different observations; their width is not the conditional uncertainty of one fixed input. Likewise, similar boxplots of targets and Q50 predictions alone do not establish paired prediction accuracy; Figure 2 provides that comparison.

**Evidence:** [results/phase2/plots/reliability_data.csv](results/phase2/plots/reliability_data.csv), [results/phase2/ood/test_id_vs_test_ood_global_metrics.csv](results/phase2/ood/test_id_vs_test_ood_global_metrics.csv), [results/phase1/metrics/test_id_grouped_operation_type.csv](results/phase1/metrics/test_id_grouped_operation_type.csv)


<!-- page -->

## Criticality-Specific Calibration

A fixed positive correction improves HI coverage under shift

For each criticality group h, the implementation computes calibration residual scores s = max(0, y - Q95). It selects an upper order statistic and adds the resulting constant q_conf(h) to Q95. Target miscoverage is 0.01 for HI and 0.05 for LO. With 1,050 calibration records per group, the selected ranks are 1,041 and 999. Model weights are not updated by this post-processing step.

| Group | Target | Calibration records | Zero scores | Added bound (ms) |
| --- | --- | --- | --- | --- |
| HI | 99% | 1,050 | 98.00% | 15.666 |
| LO | 95% | 1,050 | 98.86% | 0.000 |

![Figure 4. Raw Q95 and calibrated upper-bound coverage on held-out records, with group-specific target lines. The vertical axis is intentionally restricted to show coverage differences; markers represent empirical rates.](report/figures/04_conformal.png)

Figure 4. Raw Q95 and calibrated upper-bound coverage on held-out records, with group-specific target lines. The vertical axis is intentionally restricted to show coverage differences; markers represent empirical rates.

For HI records, coverage changes from 99.43% to 100.00% on ID and from 95.62% to 97.90% on OOD. For LO records, coverage remains 98.57% on ID and 95.14% on OOD. The zero LO correction is consistent with an already conservative base prediction and a nonnegative score that can only retain or widen the bound.

**Selection provenance.** Q95 was chosen after inspecting the pre-existing Phase 1 test-ID coverage. The ID calibration comparison is therefore exploratory rather than a fully untouched confirmation of that design choice. A future confirmatory study should choose the base quantile on validation data and reserve a new test set.

> A standard split-conformal interpretation requires appropriate exchangeability. Repeated, role-selected records within DAGs and OOD shift complicate that assumption. This report therefore treats coverage as empirical evidence, not an established finite-sample safety guarantee. Record-level marginal coverage also does not imply simultaneous coverage of every node or deadline in a DAG.

**Evidence:** [models/phase2/calibration/conformal_state.json](models/phase2/calibration/conformal_state.json), [results/phase2/calibration/coverage_by_criticality.csv](results/phase2/calibration/coverage_by_criticality.csv), [src/phase2/conformal.py](src/phase2/conformal.py)


<!-- page -->

## Subgroup Analysis

Graph size, hardware condition and selected node role

![Figure 5. Q50 MAE by graph size and DVFS level. Size bins are ordered numerically; the dashed boundary separates ID and OOD sizes. Each ID bin contains 420 records (10 DAGs); OOD bins contain 882 and 1,218 records (21 and 29 DAGs). DVFS results use OOD records only.](report/figures/05_subgroups.png)

Figure 5. Q50 MAE by graph size and DVFS level. Size bins are ordered numerically; the dashed boundary separates ID and OOD sizes. Each ID bin contains 420 records (10 DAGs); OOD bins contain 882 and 1,218 records (21 and 29 DAGs). DVFS results use OOD records only.

| Selected role (OOD) | Records | Q50 MAE (ms) | Raw Q95 coverage |
| --- | --- | --- | --- |
| Source-like | 350 | 4.99 | 99.14% |
| High-degree | 245 | 12.90 | 96.73% |
| Middle | 350 | 19.30 | 93.14% |
| Communication-heavy | 301 | 25.34 | 90.03% |
| Sink-like | 350 | 23.82 | 94.00% |

Source-like nodes have lower absolute errors than communication-heavy and sink-like nodes in this sample. Communication-heavy OOD records have raw Q95 coverage of 90.03%, illustrating why an acceptable pooled number can conceal a weaker subgroup. Node roles were selected by design; groups differ in runtime scale and graph context, so this is not a controlled causal comparison of topology.

Lower DVFS levels have greater absolute errors, but the corresponding runtimes are also longer. The OOD MAPE values across levels 0-3 are approximately 6.05%, 5.56%, 5.94% and 6.52%; thus the absolute-error trend should not be described as a monotonic relative-accuracy improvement. These observations motivate subgroup reporting rather than a claim that one feature independently causes the difference.

The stored critical-path analysis uses a longest-hop topological proxy, not a compute-weighted critical path. Its subgroup comparisons are descriptive. No subgroup significance tests or graph-cluster uncertainty estimates were performed.

**Evidence:** [results/phase2/ood/accuracy_vs_graph_size.csv](results/phase2/ood/accuracy_vs_graph_size.csv), [results/phase2/ood/grouped_ood_metrics_by_dvfs_level.csv](results/phase2/ood/grouped_ood_metrics_by_dvfs_level.csv), [results/phase2/ood/communication_role_accuracy.csv](results/phase2/ood/communication_role_accuracy.csv)


<!-- page -->

## Baseline Comparison

An exploratory comparison of runs with different budgets

| Model | Training DAGs / epochs | MAE (ms) | RMSE (ms) |
| --- | --- | --- | --- |
| MLP, no message passing | 150 / 8 | 68.70 | 99.06 |
| GNN mean | 150 / 8 | 45.72 | 71.17 |
| GNN mean without z_t | 150 / 8 | 47.89 | 71.39 |
| GNN quantile, Q50 | 400 / 103 | 10.91 | 17.46 |

![Figure 6. The saved baseline results, with training budgets shown on the labels. Baselines use 30 validation DAGs; the main model uses 50. The main model selects epoch 78 from a 103-epoch run. MAE values come directly from the saved comparison table.](report/figures/06_baselines.png)

Figure 6. The saved baseline results, with training budgets shown on the labels. Baselines use 30 validation DAGs; the main model uses 50. The main model selects epoch 78 from a 103-epoch run. MAE values come directly from the saved comparison table.

The main quantile model has the lowest recorded MAE, while the message-passing mean baseline outperforms the MLP under their reduced training budgets. This is evidence about these specific runs. Architecture, training objective, model capacity and optimization exposure are not all controlled, so the comparison does not isolate a causal benefit of graph structure or quantile loss.

The z_t-aware GNN mean has 45.72 ms MAE versus 47.89 ms without z_t. There are no repeated runs to establish whether this difference persists across initialization and training variation; statistical significance has not been assessed. Increasing loss across load bins is also insufficient by itself to prove that a trained model uses the load features.

> A stronger ablation would match training data, optimization budget and model selection; compare quantile and mean objectives on the same backbone; and repeat runs with multiple seeds. Matched-budget, repeated-seed experiments are outside the scope of this project.

**Evidence:** [results/phase2/baselines/model_comparison.csv](results/phase2/baselines/model_comparison.csv), [scripts/run_phase2_baselines.py](scripts/run_phase2_baselines.py), [src/phase2/baselines.py](src/phase2/baselines.py)


<!-- page -->

## Stress Tests and Input Sensitivity

Counterfactual inputs do not supply counterfactual ground truth

| OOD load group | Records | Q50 MAE (ms) | Q95 coverage |
| --- | --- | --- | --- |
| Other 90% | 1890 | 16.22 | 95.61% |
| Highest-load 10% | 210 | 20.55 | 93.33% |

The high-load subset is the upper decile of an evaluation-set composite of standardized memory activity, bus utilization, thermal pressure and release jitter. It uses existing simulator targets, so prediction errors can be measured. It is an exploratory stress slice, not a prospective threshold learned on training data.

![Figure 7. Two descriptive input probes using stored model outputs. Left: changing the active-core-count feature. Right: overriding memory activity, bus utilization, thermal pressure and jitter. Neither probe includes regenerated runtime targets, so neither measures accuracy under those interventions.](report/figures/07_input_stress.png)

Figure 7. Two descriptive input probes using stored model outputs. Left: changing the active-core-count feature. Right: overriding memory activity, bus utilization, thermal pressure and jitter. Neither probe includes regenerated runtime targets, so neither measures accuracy under those interventions.

The active-core-count probe changes an input from 4 to 8, 16 and 32. The predictor was trained on counts 1-4; the 32-core input is about 36 training standard deviations from the mean. Predicted Q50 and the calibrated bound decrease slightly. This records extrapolation behavior, not speedup, measured contention, or validation of a physically different multicore system.

The overload probe sets memory_active_tasks=10, bus_utilization=1.4, thermal_pressure=1.3 and release_jitter_us=900. Mean calibrated cost increases from 292.93 to 532.71 ms (+81.86%). The values exceed training ranges and are a numerical sensitivity probe; they do not establish correct predictions or maintained coverage in a realizable overload scenario.

**Evidence:** [results/phase2/drift/tail_load_stress_accuracy.csv](results/phase2/drift/tail_load_stress_accuracy.csv), [results/phase2/scalability/core_scalability_summary.csv](results/phase2/scalability/core_scalability_summary.csv), [results/phase2/drift/synthetic_overload_comparison.csv](results/phase2/drift/synthetic_overload_comparison.csv)


<!-- page -->

## Adaptive Calibration

A retrospective sequence ordered by graph identifier

The adaptive routine sorts OOD graphs by identifier within each criticality group and processes blocks of five DAGs. Before each block, it computes a correction using residuals from **all earlier blocks**. It starts with zero correction when no prior residuals are available. No future block contributes to its current bound.

> The implementation is an expanding-history method, not a fixed-length sliding window. Historical filenames retain "sliding_window" for traceability. The graph-ID order is artificial and does not establish a measured temporal-drift process.

| Group | Target | Static coverage | Expanding coverage | Mean bound: static / expanding (ms) |
| --- | --- | --- | --- | --- |
| HI | 99.00% | 97.90% | 98.67% | 328.64 / 355.59 |
| LO | 95.00% | 95.14% | 96.19% | 293.06 / 297.96 |

![Figure 8. Recorded coverage with static and past-only expanding-history corrections. The restricted vertical scale highlights the difference. All points use the same OOD records, but the adaptive method acquires earlier OOD labels while the static method does not.](report/figures/08_adaptation.png)

Figure 8. Recorded coverage with static and past-only expanding-history corrections. The restricted vertical scale highlights the difference. All points use the same OOD records, but the adaptive method acquires earlier OOD labels while the static method does not.

Coverage rises from 97.90% to 98.67% for HI and from 95.14% to 96.19% for LO. Mean bounds also rise, by about 8.20% and 1.67%, respectively. HI remains below its nominal 99% target. This demonstrates the recorded coverage-budget tradeoff for one ordering, without proving a general online coverage guarantee or superiority under other arrival sequences.

Interpretation should account for access to revealed labels, the zero-correction first block and dependence within DAGs. A temporal evaluation with label delays, alternative orders and repeated streams would be needed before making operational claims.

**Evidence:** [src/phase2/drift.py](src/phase2/drift.py), [scripts/run_phase2_drift.py](scripts/run_phase2_drift.py), [results/phase2/drift/static_vs_sliding_window_calibration.csv](results/phase2/drift/static_vs_sliding_window_calibration.csv)


<!-- page -->

## Scheduling Analysis

No independent runtime replay is present in this experiment

Each of 50 ID DAGs is planned separately on four processors (two big, two little). The predictor supplies every node/core pair at the highest DVFS level and a representative mean context. The same chosen estimates are used to construct the schedule and calculate finish times. Consequently, all deadline misses and tardiness values below are **predicted planning outcomes**.

| List policy | Assumed costs | Predicted misses | Predicted tardiness (s) |
| --- | --- | --- | --- |
| Rank-based | Q50 | 84.00% | 5.29 |
| Rank-based | Q95 | 96.00% | 6.73 |
| Rank-based | Calibrated | 98.00% | 7.40 |
| Deadline-partitioned | Q50 | 84.00% | 5.31 |
| Deadline-partitioned | Q95 | 96.00% | 6.74 |
| Deadline-partitioned | Calibrated | 98.00% | 7.42 |

![Figure 9. Predicted deadline-miss rates and tardiness using three node-cost estimators. More conservative assumed durations produce more pessimistic feasibility estimates here. This does not show measured runtime degradation caused by calibration.](report/figures/09_scheduling.png)

Figure 9. Predicted deadline-miss rates and tardiness using three node-cost estimators. More conservative assumed durations produce more pessimistic feasibility estimates here. This does not show measured runtime degradation caused by calibration.

The policy labeled HEFT in the original code uses upward ranks and earliest-finish assignment, but does not insert tasks into earlier idle gaps. It is therefore described here as HEFT-like rank-based list scheduling. The second policy uses deadline-derived priorities with the same append-only processor assignment.

Similar predicted outcomes do not establish that core count is the limiting cause. A missed deadline in one heuristic plan does not prove that no feasible plan exists. Likewise, node-level quantile or conformal bounds do not automatically provide a DAG-level deadline guarantee. Independent execution replay is needed to evaluate actual deadline-miss performance.

**Evidence:** [src/phase2/scheduling.py](src/phase2/scheduling.py), [scripts/run_phase2_scheduling.py](scripts/run_phase2_scheduling.py), [results/phase2/scheduling/realtime_metrics.csv](results/phase2/scheduling/realtime_metrics.csv)


<!-- page -->

## Additional Diagnostics

Saved measurements that help explain the experiment

**Inference timing.** The stored CPU timing CSV records one graph-level forward evaluation per graph. Times depend on graph structure and the original execution environment. They are descriptive forward-pass timings rather than a worst-case execution-time benchmark.

| Split | Mean (ms) | Median (ms) | Maximum observed (ms) |
| --- | --- | --- | --- |
| test_id | 27.20 | 13.70 | 141.86 |
| test_ood | 118.36 | 55.64 | 881.73 |

**Calibration sensitivity.** A stored test-ID sweep considers base heads Q90/Q95/Q99 and risk levels 0.01/0.05/0.10. At risk 0.01, the HI / LO corrections are 34.469 / 13.646 ms for Q90, 15.666 / 2.457 ms for Q95, and zero for Q99. This sweep uses symmetric risk levels, whereas the main setting uses 0.01 for HI and 0.05 for LO. These are exploratory sensitivity results, not a fresh test-set selection procedure.

**Mixed-criticality proxy.** Among HI records, exceeding the hypothetical LO-level raw Q95 budget occurs in 0.57% of ID and 4.38% of OOD observations. Exceeding the HI calibrated bound occurs in 0.00% and 2.10%. These are static per-record overrun rates. No runtime mode-switch controller, LO-task dropping or simultaneous multi-DAG workload was simulated, so continuous service degradation cannot be inferred.

**Embedding diagnostics.** On OOD records, embedding norm has a correlation of -0.267 with absolute Q50 error; distance from the graph-mean embedding has a correlation of +0.186. These are observational associations. Embedding magnitude is not itself a validated confidence score, and the correlations do not establish causation or independent evidence of uncertainty quality.

**Energy.** No energy measurements or energy-optimized schedules are reported. Runtime and DVFS observations alone do not quantify an energy saving.

**Evidence:** [results/phase2/ood/inference_time_vs_graph_size.csv](results/phase2/ood/inference_time_vs_graph_size.csv), [results/phase2/calibration/calibration_sensitivity_sweep.csv](results/phase2/calibration/calibration_sensitivity_sweep.csv), [results/phase2/ood/mixed_criticality_mode_switch.csv](results/phase2/ood/mixed_criticality_mode_switch.csv), [results/phase2/ood/embedding_error_correlation_test_ood.csv](results/phase2/ood/embedding_error_correlation_test_ood.csv)


<!-- page -->

## Discussion, Limitations and Future Work

Interpretation and directions for further evaluation

| Evidence | Supported reading | Remaining limitation |
| --- | --- | --- |
| Held-out simulator predictions | Recorded point error and quantile coverage | No physical-hardware validation |
| Larger-graph test split | Degradation on this structural shift | Not all forms of distribution shift |
| HI / LO correction | Observed coverage-budget tradeoff | Dependence and shift limit guarantees |
| Reduced-budget baselines | Performance of these recorded runs | No controlled attribution of gains |
| Input overrides | Response of predictions to feature changes | No new targets or accuracy estimate |
| Estimated schedules | Feasibility under assumed node costs | No independent execution replay |

**Model and preprocessing provenance.** Phase 1 fits preprocessing on training data and selects model weights by validation loss. In the retained Phase 2 execution path, importing the extracted Phase 1 module also refits training statistics and writes preprocessing/configuration artifacts. This contradicts a strict load-only description. With identical training data the statistics may match, but the path should be refactored and verified before a new experiment is called a fully frozen reproduction. A pure load-only inference path remains an implementation improvement.

**Statistical scope.** There is one recorded seed, 50 evaluation DAGs per split and repeated contexts within graphs. No confidence intervals for aggregate metrics or repeated-run significance claims are made. The Q95 choice used prior ID-test information. These constraints do not invalidate the recorded descriptive metrics, but limit confirmatory claims and theoretical guarantees.

**Prioritized follow-up experiments.** First, separate pure model definitions from training and preprocessing side effects, and verify load-only prediction equivalence. Second, match baseline data and training budgets and repeat seeds. Third, reserve a new test set for calibration design and use a graph-aware sampling/calibration analysis. Fourth, replay fixed schedules against independent simulator runtimes before assessing deadline performance. These are proposed extensions, not completed results.

> The substantive result is a documented experimental pipeline with identifiable strengths and failure modes: accurate simulator point predictions, conservative ID upper quantiles, subgroup weaknesses under larger-graph shift, and a clear separation between prediction-based planning and execution-based validation.

**Evidence:** [src/phase1/bootstrap.py](src/phase1/bootstrap.py), [src/_extracted_phase1.py](src/_extracted_phase1.py), [report/validation/checks.json](report/validation/checks.json)


<!-- page -->

## Artifacts and Reproducibility

Code, data and experimental outputs

The project repository includes model checkpoints, experimental notebooks, prediction tables, figures and the dataset. The following artifacts support inspection of the experiments and reproduction of the reported summaries.

| Artifact | Location / purpose |
| --- | --- |
| Project overview | README.md |
| Course report | REPORT.md / REPORT.pdf |
| Readable browser version | report/research_report.html |
| Report figures | report/figures/ (PNG and vector PDF) |
| Dataset restoration | python scripts/prepare_data.py |
| Numerical consistency check | python scripts/audit_saved_results.py |
| Original predictions and tables | results/phase1/ and results/phase2/ |
| Weights and preprocessing | models/phase1/ and models/phase2/ |
| Source data / code checksums | report/validation/source_hashes.json |
| Archived documents | docs/archive/ |

**Data access and numerical verification.** Tables and figures are already included. Dataset restoration only decompresses and verifies files. The audit recalculates summary arithmetic from saved outputs and checks agreement with stored tables; it does not run models or regenerate experimental results. Small floating-point/CSV rounding differences are allowed, far below the displayed precision.

**Document generation.** Install requirements-report.txt, then run `python scripts/build_report_figures.py` and `python scripts/build_research_report.py`. These commands use existing results only. The PDF, HTML and Markdown share one editorial source in `report/content.py`. Dataset restoration and the numerical audit use only the Python standard library.

**Implementation notes.** The training and Phase 2 scripts include the preprocessing import side effects described in the discussion section. The adaptive-calibration output filenames use `sliding_window`, while the implemented method uses an expanding history. Report figures are stored in `report/figures/`; notebook outputs and additional diagnostics are available under `notebooks/` and `results/`.

> Project repository: https://github.com/arminmahmudinezhad-gif/dag-runtime-predictor

