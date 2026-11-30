# Repository structure and compatibility map

| Area | Responsibility |
|---|---|
| sts2_env/core, run, content packages | Inherited simulator mechanics, with retained project modifications |
| sts2_env/gym_env | Separate Combat, Compact, Card PPO and strategy contracts |
| scripts | Training, evaluation, diagnostics and original protocol entry points |
| experiments/origin_diversity | Descriptive lazy access to canonical diversity/admission/recovery modules |
| phase8 | Canonical source-bound diversity/admission/recovery implementation |
| configurations | Reported training contracts; no executable seed allocation |
| tools | Stable saved-statistics, inventory and static checks |
| release/phase9c_v1 | Immutable byte-bound evidence and compact statistical backend |
| reporting | All-root training diagnostics and retained critic summaries |
| tests | Source tests plus non-gameplay interface checks |
| docs | Current method, reproduction, environment, provenance and extension guides |
| provenance | Original lineage/hash fields and derived publication inventory |
| report | Separate five-page report and two-page appendix; historical and supplied sources |

## Document migration

| Former path | Current guide | Compatibility |
|---|---|---|
| CHECKPOINTS.md | docs/checkpoints.md | Stable root redirect retained |
| CONTRACTS.md | docs/architecture.md | Incoming links updated |
| ENVIRONMENT.md | docs/environment.md | Incoming links updated |
| REPRODUCIBILITY.md | docs/reproducibility.md | Stable root redirect retained |
| RESULTS.md | docs/results.md | Stable root redirect retained |
| SOURCE_INCLUSION_MANIFEST.md | docs/source_provenance.md | Stable root redirect retained |
| VALIDATION.md | docs/validation.md | Incoming links updated |
| WITHHELD_CONTENT.md | docs/external_inputs.md | Incoming links updated |

STAGING_VALIDATION.md was a redundant preparation receipt and is removed from the active tree. Its bytes remain in Git history. The detailed generated Markdown source table was consolidated into the machine-readable inventory plus the [source guide](source_provenance.md); original source hashes remain available there.

## Source paths intentionally preserved

No canonical research source file was moved. The [semantic module map](../experiments/origin_diversity/) exposes descriptive attribute names over the same backend objects. This preserves code filenames, import identity, source-binding checks and checkpoint/protocol references.

Historical source-bound paths cannot be renamed safely by editing documentation alone: admission/recovery contracts contain path and source-hash checks. Rebinding those contracts would change the scientific execution prerequisites. Semantic access and navigation are used instead.

The archived statistics backend is kept at its original location because its manifest binds exact paths and bytes. The three public tools remain the supported entry points. The optional NumPy driver recomputes conditional resamples; it is not redundant with the standard-library retained-interval workflow.

Small repeated damage/block helpers in inherited simulator files and synthetic test fixtures were identified. They remain separate because consolidating them would require simulator-fidelity validation outside this maintenance task. Protocol-specific configuration readers enforce different role/version/ownership contracts and are not merged based on similar names.

## Retained identifiers

phase6r identifies compact saved evidence; phase7g identifies card training diagnostics; phase7h identifies the independent paired card assessment; phase8 identifies diversity protocols. Earlier phase5/S2D/S2F script names distinguish historical simulator/version/assessment protocols, not interchangeable evaluation commands.

Evidence keys, statistical output keys, model metadata, source snapshots, report text, protocol version constants and owner labels retain their historical identifiers. [Experiment navigation](experiments.md) explains them without requiring chronological project knowledge.
