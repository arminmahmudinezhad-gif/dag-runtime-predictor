# Presentation revision - 6 December 2026

This package prepares the existing DAG project for research review. No experiment was rerun.

## Completed

- Replaced the English report with a shared-source 14-page PDF, Markdown and HTML version.
- Synchronized baseline, inference-time and primary-result values with the saved numerical files.
- Produced nine clearly captioned report figures in PNG and vector PDF; corrected numeric graph-size ordering and distinguished empirical, descriptive and predicted outcomes.
- Corrected expanding-history terminology and the description of the append-only HEFT-like policy.
- Removed unsupported causal, physical-hardware, energy and safety conclusions.
- Rewrote README and data instructions.
- Bundled the exact original dataset with per-file and archive SHA-256 checksums; verified restoration without model execution.
- Added a saved-result consistency audit and report-only build scripts.
- Retained old reports under docs/archive with explicit superseded notices.

## Preserved

All files under models/, results/, src/ and notebooks/ are byte-identical to the inspected GitHub snapshot. The local original dataset was archived without regenerating its records. Original notebook outputs retain historical figures and labels; report/figures contains the revised presentation.

## Limitations that need further work

A report revision cannot supply matched-budget baseline runs, new test data, graph-aware calibration guarantees, independent schedule replay or hardware measurements. These are stated as limitations/proposed experiments. The legacy Phase 2 loader still has training-preprocessing refit/write side effects and has not been refactored or run in this revision.

## Verification

See report/validation/ for numerical checks, source hashes, preservation checks and dataset validation. PDF pages were rendered and visually inspected. These checks do not constitute a fresh end-to-end execution of the research pipeline.

This revision packages the report and supporting artifacts for repository publication. No email was sent as part of this revision.
