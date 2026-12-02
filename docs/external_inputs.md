# External Inputs and Public Research Materials

This repository includes the Python-native simulator and research implementation, finalized report PDFs, experimental summaries, and selected saved-outcome evidence. Some inputs needed for live agent execution or exact historical experiment replay are not distributed.

## Additional Inputs for Agent Execution

- **Trained policies:** Four public inference-only derivatives—Combat V1 and the three predefined Card PPO update-32 roots—are recorded under public_inference in [`models.json`](../models.json) but are not included in the source tree. Historical complete archive identities remain in the original fields. See [checkpoint interfaces](checkpoints.md).
- **Game reference data:** The exact game-derived `docs/CARDS_REFERENCE.md` and matching reference corpus (or a compatible verified cache) are required for the frozen simulator workflows. These data are not bundled.
- **Historical experiment state:** Certain training, evaluation, admission, and recovery workflows require original source bindings, development allowlists, origin/role assignments, RNG records, and protocol-specific artifacts that are not provided in this repository.

The public source and saved-statistics workflows remain inspectable without these materials. Their absence prevents claiming a verified fresh-install agent run or exact historical training reproduction. Applicable rights and access requirements for third-party game data and model artifacts must be respected.

The [published checkpoint Release](https://github.com/tlltile/sts2-hybrid-RL/releases/tag/v1.0.0-course-final) provides all four verified inference-only models; public downloads and model loading have been checked. The bounded root-1 demonstration was verified with exact locally generated reference inputs. A fresh complete-runtime installation and obtaining matching game reference data on a recipient machine remain unverified. [External asset identities](../provenance/external_assets.json) document the original research archives and public derivatives. Follow the [reproduction guide](instructor_reproduction.md) for the supported public workflow.

These public checkpoints are tensor-only inference derivatives; the original complete training archives, including optimizer and ownership records, remain outside the public distribution. [Local reference setup](reference_setup.md) generates the exact Markdown and typed cache without requiring raw C# files during the verified runtime path. Generated references remain game-derived, and their public redistribution rights have not been established.

## Materials Not Distributed

The repository does not include raw decompiled C# sources, DLL/PCK or other game assets, or C# bridge build projects. Credentials, local environments, generated caches, raw experiment output trees, complete case journals, internal origin/role/RNG ledgers, and intermediate optimizer/checkpoint histories are also excluded.

Detailed case journals and some historical training-recovery artifacts are not distributed. Published reporting retains the documented aggregate results, aligned anonymous outcomes and the necessary scientific provenance.

## Published Evidence and Provenance

The published statistics preserve aligned anonymous outcomes, aggregate comparisons, and diagnostics for all three Card PPO roots. The [training update table](../reporting/training_updates.csv) excludes its original source-locator column while retaining the numeric observations; the corresponding provenance record documents that transformation.

Current publication file identities are recorded in [`EXPORT_MANIFEST.json`](../EXPORT_MANIFEST.json), while [source provenance](source_provenance.md) retains original source identities and relevant historical transformations. See [reproducibility](reproducibility.md) for supported analyses and execution limits.

The upstream simulator and game-related contributions are acknowledged in [upstream attribution](../UPSTREAM_ATTRIBUTION.md). The original author has granted written permission to use, modify, and publicly redistribute the Python simulator code as part of this project for non-commercial personal, academic, and research purposes. See [Upstream Permission](../UPSTREAM_ATTRIBUTION.md#upstream-permission).

This permission does not establish redistribution rights for separately owned game assets or other third-party materials.
