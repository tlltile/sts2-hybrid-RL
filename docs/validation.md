# Validation and Integrity

This guide describes the checks supported by the published repository, the additional source-migration test suite, and the limits of what those checks establish. Saved-statistics reproduction and static integrity checks do not require loading the trained policies.

## Saved-Statistics and Integrity Checks

Run from the repository root with Python 3.12:

```bash
python -I -B tools/reproduce_statistics.py
python -I -B tools/verify_package.py
python -I -B tools/static_dependencies.py
```

These commands reconstruct supported statistics from preserved outcomes, check the current export manifest and research source bindings, and inspect Python syntax/import paths. They do not execute gameplay, train models, or load checkpoints.

For a separate comparison against the original source baseline, with the required Git history available:

```bash
python -I -B tools/verify_migration.py --git-baseline
```

The historical statistics manifest and the current export manifest describe different file layouts; their hashes are not interchangeable.

## Non-Gameplay Migration Tests

With the recorded development and Torch dependencies installed:

```bash
python -I -B tools/run_migration_tests.py
```

This suite includes focused interface tests, synthetic admission/recovery/launcher checks, and migration-preservation tests. It reports selected test IDs and unrun groups with their reasons. Runtime tripwires prevent checkpoint loading, native RNG construction, model inference, and Adam optimization steps.

Ten event-catalog tests require unavailable historical catalog/G1/owner inputs. Six checkpoint-loading tests are excluded from this non-gameplay validation. Neither group should be counted as passing.

A known LF/CRLF source-byte discrepancy predates the directory migration. The combat fixture verifies that mismatched production source bytes are rejected and uses temporary fixture bytes matched against the original immutable hashes; it does not weaken production guards.

## Scientific Integrity and Execution Limits

The directory migration preserved the reported simulator/agent algorithms, saved experimental outcomes, model metadata, and statistical computations. The statistics backend was moved without byte changes; edits to relocated orchestration modules were limited to imports, paths, and repository-root handling. The finalized report PDFs are preserved separately from subsequent documentation revisions.

Current file hashes are recorded in [`EXPORT_MANIFEST.json`](../EXPORT_MANIFEST.json). Original source identities and reversible migration edits are documented in the [repository map](repository_map.md) and [provenance records](../provenance/path_migration.json).

Static checks and synthetic fixtures do not establish a working fresh installation, full-agent inference, exact training reproduction, or equivalence to the latest Steam version. Historical sealed protocols require their original revision and inputs. Public checkpoints and other reference resources remain outside the repository, as detailed in [reproducibility](reproducibility.md) and [external inputs](external_inputs.md).
