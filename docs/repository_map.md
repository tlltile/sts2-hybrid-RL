# Repository Map

Overview of the repository layout and primary entry points:

| Path | Description |
| :--- | :--- |
| `sts2_env/` | Python-native simulator mechanics, observations, Gymnasium environments, and hybrid controllers |
| `scripts/` | Training, evaluation, parity audits, and diagnostic scripts |
| `experiments/origin_diversity/` | Training-origin diversity protocols (`Sparse64` vs. `Sparse128`) and evaluation runners |
| `reproducibility/saved_statistics/` | Saved CSV/JSON evaluation artifacts and statistical recovery scripts |
| `reporting/` | Training update logs (`training_updates.csv`) and summary metrics |
| `tools/` | Checkpoint downloader, package verification, and static dependency checks |
| `configurations/` | Frozen training configurations and release metadata |
| `docs/` | Architecture, environment setup, reproduction, and validation guides |
| `report/` | Course final report, supplementary appendix, figures, and LaTeX sources |
| `tests/` | Unit tests and simulator parity test suite |

## Key Entry Points

- `tools/reproduce_statistics.py`: Standard-library reconstruction of all reported tables and summary statistics.
- `reproduce_results.py`: Optional NumPy bootstrap resampling for confidence intervals.
- `tools/checkpoints.py`: Downloads and SHA256-verifies pretrained checkpoints from the GitHub Release.
- `run_agent.py`: Runs single-origin demonstrations or model verification checks on CPU.
