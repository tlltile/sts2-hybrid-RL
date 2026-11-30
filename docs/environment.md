# Dependencies and environment

## Statistics and packaging

Primary statistics, manifest verification, static analysis and Git-export helpers use Python 3.12 standard library only. Git is additionally required for tools/export_git.py. No simulator installation, GPU or game is needed. The optional reproduce_results.py uses NumPy for original paired resampling and was checked with NumPy 2.5.4.

## Full source and conditional live runtime

[pyproject.toml](../pyproject.toml) retains core Gymnasium/NumPy dependencies, the training extra for Torch/SB3/sb3-contrib, and pytest development dependencies. The derived packaging metadata explicitly includes scripts, semantic experiments and canonical diversity namespaces, strategy/schema JSON and the web HTML. No training or gameplay algorithm changed.

[requirements-frozen.txt](../requirements-frozen.txt) retains the recorded Windows dependency pins: NumPy 2.5.4, Gymnasium 1.4.0, Torch 2.14.0+cu130, stable-baselines3/sb3-contrib 2.9.2, plus recorded transitive packages. The historical runtime was Windows x64 / Python 3.12.10; a recorded validation runtime used 3.12.13. [uv.lock](../uv.lock) is retained historical metadata, not a fresh resolver result for the derived project metadata.

Installing Torch alone does not supply the simulator's reference data, matching policies or protocol state. The recorded Torch wheel is large; fresh dependency installation has not been validated. Package discovery/data patterns and Python import modules were inspected statically. Fresh installation, runtime imports, wheel portability and live inference were not verified here.

Some source helpers use platform-specific msvcrt/fcntl branches. The bridge/web/parity parts of the full Python package remain source-complete but may require their own external runtime/trace inputs. No C# bridge build or game installation is bundled.

## Tests

The original tests are included with their fixtures and dependencies for inspection. They may create native environments, use reference corpora or require historical artifacts. Running the suite is outside the supported non-gameplay validation and is not a supported saved-statistics check.
