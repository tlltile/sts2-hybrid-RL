# Validation and integrity

From the repository root:

    python -I -B tools/reproduce_statistics.py
    python -I -B tools/verify_package.py
    python -I -B tools/static_dependencies.py
    python -I -B tools/verify_migration.py --git-baseline

The first three established entry points remain stable. Git history is required only for the independent baseline comparison. All evidence integrity checks remain enabled; historical and current manifest identities are separate.

## Migration fixtures

With the recorded development/Torch dependencies:

    python -I -B tools/run_migration_tests.py

This reviewed non-gameplay suite includes the previous 16 focused checks, additional synthetic admission/recovery/launcher tests and migration-proof tests. It prints every unrun group/reason and every selected test ID. Runtime tripwires reject checkpoint loading, native RNG construction, model inference and Adam steps. Ten event-catalog tests require non-public historical catalog/G1/owner inputs. Six other tests require checkpoint loading and are prohibited in this validation. These tests are not represented as passed.

The published LF/native-source mismatch predates the migration. The combat fixture explicitly proves production drift rejection, then uses temporary source bytes that must exactly match the unchanged immutable hashes. No production pin or verification condition is relaxed.

## Scientific preservation

Both final PDFs, model metadata, all simulator/agent algorithms, configuration values, saved outcomes and statistical computation are unchanged. The relocated statistics backend is byte-identical. Moved orchestration source edits are restricted to import/module/path references and repository-root depth.

Static checks and synthetic fixtures do not establish full end-to-end runtime equivalence. Historical sealed protocols need the original revision and artifacts; missing public weights/references remain [execution limitations](reproducibility.md).

Current hashes are in EXPORT_MANIFEST.json. Original hashes and reversible migration records are verified against baseline Git objects independently. The [physical path map](repository_map.md) records every move.
