# Source Provenance and Research Contributions

The [source inventory](../provenance/source_inventory.json) records file-level source identities, hashes, dependencies, and historical path mappings. [`EXPORT_MANIFEST.json`](../EXPORT_MANIFEST.json) records the current repository file hashes. The inventory export_sha256/bytes fields bind current files; original_sha256 fields retain historical source identity. The inventory and export manifest have null self/cyclic bindings, with the inventory bytes bound by the export manifest. Separately retained assets are indexed in [external_assets.json](../provenance/external_assets.json), not represented as physical repository files. tools/verify_package.py checks both current membership and hash/length agreement.

## Source and Contribution Boundaries

- **Upstream environment:** the Python-native simulator and core infrastructure originate from [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), using retained base commit `5d874e855ae1d0550d5c30416fadd7dbb0d133b7`.
- **Learning libraries:** Combat/Compact PPO use established SB3-contrib MaskablePPO; the Card PPO implementation uses PyTorch.
- **Project work:** hybrid agent integration and strategic dispatch, candidate-aware card selection, complete-episode credit assignment, diagnostic experiments, matched comparisons, and saved-outcome analysis.

See [upstream attribution](../UPSTREAM_ATTRIBUTION.md) and the [architecture guide](architecture.md) for details.

## Provenance and Reproduction

The relocated origin-diversity modules and statistics files retain source identity and migration records. [`provenance/path_migration.json`](../provenance/path_migration.json) and the [repository map](repository_map.md) document original-to-current paths and preservation checks.

Historical source hashes and experiment identifiers remain traceable, while the current export manifest binds the published file contents. See [validation](validation.md) for integrity checks and [reproducibility](reproducibility.md) for available research inputs.
