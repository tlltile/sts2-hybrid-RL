# Saved-statistics reproducibility

[saved_statistics/](saved_statistics/) contains the standard-library analysis backend, its current integrity manifest and original saved inputs. Evidence filenames retain their scientific protocol identifiers; their bytes are unchanged.

From the repository root:

    python -I -B tools/reproduce_statistics.py
    python -I -B tools/verify_package.py
    python -I -B tools/static_dependencies.py
    python -I -B tools/verify_migration.py --git-baseline

The last command requires Git and original history; it independently compares every moved file with its baseline Git object. The three established commands remain stable. None performs gameplay, training, inference or checkpoint loading.

The original statistics manifest is preserved byte-for-byte under [provenance](../provenance/historical_statistics_manifest.json). The active manifest uses current paths with unchanged evidence hashes. See [reproduction boundaries](../docs/reproducibility.md).
