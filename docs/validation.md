# Validation and Integrity

This guide describes the checks supported by the published repository, the additional source-migration test suite, and the limits of what those checks establish. Saved-statistics reproduction and static integrity checks do not require loading the trained policies.

## Saved-Statistics and Integrity Checks

Run from the repository root with Python 3.12:

```bash
python -I -B tools/reproduce_statistics.py
python -I -B tools/verify_package.py
python -I -B tools/static_dependencies.py
```

These commands reconstruct supported statistics from preserved outcomes, check the current export manifest, source-inventory membership/hash/length consistency and research source bindings, and inspect Python syntax/import paths. They do not execute gameplay, train models, or load checkpoints.

For a separate comparison against the original source baseline, with the required Git history available:

```bash
python -I -B tools/verify_migration.py --git-baseline
```

The historical statistics manifest and the current export manifest describe different file layouts; their hashes are not interchangeable.

Migration verification covers the original 29 source/evidence moves and 10 reversible test-module renames. The latter preserve test logic and change fixture imports/selectors only; [semantic names](semantic_naming.md) explain both moved and retained items.

Current-inventory regression checks use only the standard library:

```powershell
python -I -B tests/test_export_inventory.py
python -I -B tests/test_checkpoint_delivery.py
python -I -B tests/test_reference_setup.py
python -I -B tests/test_semantic_naming.py
```

They reject stale hashes or lengths, missing/obsolete records and cyclic self-hashes while allowing historical source hashes to differ from published bytes. Additional fixtures reject stale launcher pins, missing undeclared inputs, mismatched supplied references and path escapes. Package verification reports the excluded reference Markdown explicitly and verifies it if supplied; it does not waive the launcher's requirement for that file.

Delivery tests use offline streams and synthetic metadata: corrupt/interrupted downloads never replace existing files, and draft/wrong-tag/foreign/missing assets fail. Reference fixtures reject changed corpora and mismatched existing Markdown. Semantic fixtures check current selector classes and fixture imports. These checks neither publish assets nor execute gameplay.

With the recorded Torch dependencies, inference-export format tests are:

```powershell
python -I -B tests/test_inference_exports.py
```

These synthetic tests reject training fields, unknown archives, changed shapes/dtypes/buffers, invalid architecture/interface/provenance and inappropriate format selection. Actual four-model tensor equality and fixed-observation output comparisons were checked separately, with only the already authorized bounded seed-42 demo.

## Non-Gameplay Migration Tests

With the recorded development and Torch dependencies installed:

```bash
python -I -B tools/run_migration_tests.py
```

This suite includes focused interface tests, synthetic admission/recovery/launcher checks, and migration-preservation tests. It reports selected test IDs and unrun groups with their reasons. Runtime tripwires prevent checkpoint loading, native RNG construction, model inference, and Adam optimization steps.

Ten event-catalog tests require unavailable historical catalog/G1/owner inputs. Six checkpoint-loading tests are excluded from this non-gameplay validation. Neither group should be counted as passing.

A known LF/CRLF source-byte discrepancy predates the directory migration. The combat fixture verifies that mismatched production source bytes are rejected and uses temporary fixture bytes matched against the original immutable hashes; it does not weaken production guards.

## Scientific Integrity and Execution Limits

A separate CPU check loaded all four final sanitized models and ran root 1 on development seed 42 for two card decisions with the exact external references. All launcher source, model and controller checks remained enabled. It ended at `demo_cutoff` after 46 native decisions, not a boss clear. This does not cover complete episodes, all-root gameplay, every strategic branch, fresh dependency installation or historical experiment reproduction.

The directory migration preserved the reported simulator/agent algorithms, saved experimental outcomes, model metadata, and statistical computations. The statistics backend was moved without byte changes; edits to relocated orchestration modules were limited to imports, paths, and repository-root handling. The finalized report PDFs are preserved separately from subsequent documentation revisions.

Current file hashes are recorded in [`EXPORT_MANIFEST.json`](../EXPORT_MANIFEST.json). Original source identities and reversible migration edits are documented in the [repository map](repository_map.md) and [provenance records](../provenance/path_migration.json).

Static checks and synthetic fixtures do not establish a working fresh installation, full-agent inference, exact training reproduction, or equivalence to the latest Steam version. Historical sealed protocols require their original revision and inputs. Public checkpoints and other reference resources remain outside the repository, as detailed in [reproducibility](reproducibility.md) and [external inputs](external_inputs.md).
