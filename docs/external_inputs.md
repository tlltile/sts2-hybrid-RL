# External Inputs and Public Research Materials

This repository includes the Python-native simulator and research implementation, finalized report PDFs, experimental summaries, and selected saved-outcome evidence. Some inputs needed for live agent execution or exact historical experiment replay are not distributed.

## Additional Inputs for Agent Execution

- **Trained policies:** Four public inference-only derivatives—Combat V1 and the three predefined Card PPO update-32 roots—are recorded under public_inference in [`models.json`](../models.json) but are not included in the source tree. Historical complete archive identities remain in the original fields. See [checkpoint interfaces](checkpoints.md).
- **Game reference data:** The exact game-derived `docs/CARDS_REFERENCE.md` and matching reference corpus (or a compatible verified cache) are required for the frozen simulator workflows. These data are not bundled.
- **Historical experiment state:** Certain training, evaluation, admission, and recovery workflows require original source bindings, development allowlists, origin/role assignments, RNG records, and protocol-specific artifacts that are not provided in this repository.

The public source and saved-statistics workflows remain inspectable without these materials. Their absence prevents claiming a verified fresh-install agent run or exact historical training reproduction. Applicable rights and access requirements for third-party game data and model artifacts must be respected.

The retained local bundle contains all four hash-matched model archives and the exact reference Markdown; the local 579-file Card Reference corpus also matches every frozen-source hash. Separate CPU model loading and a bounded root-1 demonstration passed with these inputs. Recipient access and fresh installation remain unverified. [External asset identities](../provenance/external_assets.json) preserve separately retained metadata, including historical allowlist/report archive identities. See the [reproduction guide](instructor_reproduction.md) for a private delivery layout.

The [v1.0.0-course-final Release](https://github.com/tlltile/sts2-hybrid-RL/releases/tag/v1.0.0-course-final) distributes verified tensor-only inference derivatives. Original complete archives retain optimizer/ownership records privately; public derivatives exclude them. [Local reference setup](reference_setup.md) can reproduce the exact Markdown and typed cache without copying raw C# into the runtime tree. Those outputs remain game-derived; no public redistribution clearance is asserted.

## Materials Not Distributed

The repository does not include raw decompiled C# sources, DLL/PCK or other game assets, or C# bridge build projects. Credentials, local environments, generated caches, raw experiment output trees, complete case journals, internal origin/role/RNG ledgers, and intermediate optimizer/checkpoint histories are also excluded.

Some historical research archives contained source-case identifiers, workstation paths, or additional raw evidence. Public reporting instead uses selected, documented aggregate results and anonymized outcome data; those historical archives are not prerequisites for reading the published report.

## Published Evidence and Provenance

The published statistics preserve aligned anonymous outcomes, aggregate comparisons, and diagnostics for all three Card PPO roots. The [training update table](../reporting/training_updates.csv) excludes its original source-locator column while retaining the numeric observations; the corresponding provenance record documents that transformation.

Current publication file identities are recorded in [`EXPORT_MANIFEST.json`](../EXPORT_MANIFEST.json), while [source provenance](source_provenance.md) retains original source identities and relevant historical transformations. See [reproducibility](reproducibility.md) for supported analyses and execution limits.

The upstream simulator and game-related contributions are acknowledged in [upstream attribution](../UPSTREAM_ATTRIBUTION.md). Publication of this source repository does not grant a blanket license to separately owned game assets or other third-party materials.
