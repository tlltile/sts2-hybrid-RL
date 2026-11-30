# Source provenance and current inventory

The [machine-readable inventory](../provenance/source_inventory.json) provides original source labels and SHA256s, lineage, direct dependencies, execution boundaries and derived publication bindings. The [export manifest](../EXPORT_MANIFEST.json) binds current file bytes; it excludes itself to avoid a self-hash cycle.

The simulator and RL algorithms remain intact; origin-diversity modules and saved statistics have been physically relocated with explicit import/path-only source edits. Original-source and source-allowlist records are historical lineage, not a claim of independent authorship or current file layout. Current documentation migrations, compatibility paths and new files are described by the inventory's physical_migration metadata and [repository map](repository_map.md).

## Contribution boundaries

- Python-native simulator and infrastructure: inherited from [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), retained upstream base 5d874e855ae1d0550d5c30416fadd7dbb0d133b7.
- Combat/Compact PPO optimizer: established SB3-contrib MaskablePPO.
- Project extensions: hybrid interfaces and Arm D integration; candidate-aware Card PPO and complete-episode credit accounting; controlled experiments, diagnostics and paired analysis.
- PyTorch supplies tensor and optimization facilities. No new PPO algorithm or global candidate-scoring novelty is claimed.

See [full upstream attribution](../UPSTREAM_ATTRIBUTION.md). No blanket license is applied over inherited or game-derived material.

## Historical fields versus current publication

Original source hashes, protocol labels, original access assessments and prior delivery records are preserved as history. They are not current publication-status instructions. Separately retained checkpoints/reference corpora do not become publicly available merely because source code is published.

The detailed generated Markdown per-file table was redundant with the JSON inventory and is no longer duplicated. Source hashes were preserved there. The redundant preparation receipt remains accessible in Git history; current technical scope is in [validation](validation.md).

See [external inputs](external_inputs.md) and [environment](environment.md) for genuine runtime limitations.

The original source allowlist retains historical research paths. It is not the current membership list: EXPORT_MANIFEST.json and current inventory keys identify the physical tree. The immutable historical statistics manifest and source hash fields are retained separately from active current-path bindings.
