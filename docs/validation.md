# Validation and integrity

From the repository root:

    python -I -B tools/reproduce_statistics.py
    python -I -B tools/verify_package.py
    python -I -B tools/static_dependencies.py

These checks reconstruct supported saved statistics, enforce evidence and export hashes, and inspect Python syntax/local module paths. They do not prove fresh-install simulator compatibility.

## Structural checks

The semantic experiment interface is checked with:

    python -I -B tests/test_experiment_navigation.py

It tests lazy imports, canonical module identity, deterministic exposure-index fixtures and package discovery. Existing synthetic metadata-contract tests exercise the unchanged backend. They do not load policy checkpoints, train or evaluate gameplay. Full simulator/fixture tests are outside these non-gameplay checks.

All canonical research source files, archived statistics scripts/evidence, model metadata, configuration contracts and the main report remain byte-identical across this organization update. The static checker includes the new experiments namespace. Original import identities, source-bound paths and protocol keys remain unchanged.

## Reporting artifacts

The [five-page Final Report](../report/EE6885_Final_Report.pdf) and [two-page Supplementary Appendix](../report/EE6885_Supplementary_Appendix.pdf) remain separate. Their hashes and source notes are in [report documentation](../report/README.md). The appendix PDF and supplied LaTeX are copied exactly.

The statistics manifest binds 20 files. Current publication files are bound by EXPORT_MANIFEST.json. Derived text uses UTF-8/LF; supplied scientific artifacts preserve exact bytes; .gitattributes prevents Git content conversion.

## Limits

Passing static/import/fixture checks is not full behavioral equivalence or end-to-end training reproduction. Public checkpoint binaries and exact external references are absent. All three Card PPO roots and inconclusive findings are retained. See [reproducibility](reproducibility.md) and [external inputs](external_inputs.md).

Source provenance preserves historical protocol identifiers and original-source bindings. Those records describe their original contexts, rather than current release approval states. See [path mapping](repository_map.md).
