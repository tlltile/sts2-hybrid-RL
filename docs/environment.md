# Dependencies and Environment

This guide distinguishes the lightweight saved-statistics workflow from the additional dependencies and reference data needed for native simulation, agent inference, or training. See [reproducibility](reproducibility.md) for execution boundaries.

## Saved Statistics and Repository Checks

The following commands use Python 3.12 and its standard library; they do not require a simulator installation, GPU, or game assets:

```bash
python -I -B tools/reproduce_statistics.py
python -I -B tools/verify_package.py
python -I -B tools/static_dependencies.py
```

Git is additionally needed for `tools/export_git.py` and Git-based source-history verification. The optional `reproduce_results.py` uses NumPy for paired statistical resampling and was checked with NumPy 2.5.4:

```bash
python -I -B reproduce_results.py
```

These commands analyze preserved outcomes and repository integrity; they do not train policies or run gameplay.

## Native Simulator and Training Dependencies

- [`pyproject.toml`](../pyproject.toml) specifies the core Gymnasium/NumPy dependencies, optional Torch/Stable-Baselines3/SB3-contrib training dependencies, and pytest development requirements. Its packaging metadata includes research scripts, the origin-diversity implementation package, simulator schemas/configuration data, and web resources.
- [`requirements-frozen.txt`](../requirements-frozen.txt) records the historical Windows environment, including NumPy 2.5.4, Gymnasium 1.4.0, Torch 2.14.0+cu130, and Stable-Baselines3/SB3-contrib 2.9.2, together with transitive dependencies.
- The recorded training runtime used Windows x64 and Python 3.12.10; a separate validation runtime used Python 3.12.13. [`uv.lock`](../uv.lock) is retained as historical lock metadata and has not been regenerated for the current packaging layout.

These dependency records describe the original experimental environment; a fresh installation and full runtime portability have not been independently validated. Installing the Python packages alone does not provide the checkpoints, matching game-derived reference corpus, or historical protocol state needed for live execution. See [checkpoint interfaces](checkpoints.md) and [external inputs](external_inputs.md).

Some modules use platform-specific `msvcrt` or `fcntl` branches. Bridge, web, and parity functionality may require additional runtime or trace inputs. No C# bridge build or game installation is bundled.

## Testing and Validation

Source tests and fixtures are provided under [`tests/`](../tests/). Individual tests may require native simulator dependencies, reference corpora, model weights, or historical protocol artifacts.

For the supported non-gameplay checks, use the standard-library commands above and the [validation guide](validation.md). Passing these checks confirms the stated statistics and integrity properties, not full agent inference, training reproduction, or platform equivalence.
