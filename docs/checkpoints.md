# Model Checkpoints and Interfaces

The repository records the final model interfaces and checkpoint identities, but **does not include model weight files**. Four final sanitized checkpoint archives—one Combat V1 policy and three Card PPO learners—are held separately from the public source. Historical optimizer states and intermediate checkpoints are also not distributed here.

## Policy Interfaces

| Model | Observation and action interface | Role in the research |
|---|---|---|
| Combat PPO V1 | 217 observation values; 115 masked actions | Frozen tactical policy used during Card PPO comparisons; the recorded final archive is mixed-HP root 1 |
| Card PPO roots 1–3 | 2,810 public observation values; 17 offer-position-or-Skip actions | Three predefined update-32 learners, all retained without selecting a best root |
| Compact Combat M0/M1 | 482 observation values; 115 actions | Separate controlled representation study, not substituted for Combat V1 in the hybrid |

[`models.json`](../models.json) provides the recorded checkpoint paths, original and sanitized archive SHA256 values, Card PPO tensor identities, model configuration, and historical Python/package runtime. The four final checkpoint paths are:

- Combat V1: `checkpoints/combat_v1.zip`
- Card PPO: `checkpoints/card_root_1.pt`, `checkpoints/card_root_2.pt`, and `checkpoints/card_root_3.pt`

These paths describe the expected local layout for separately supplied files; they are **not** downloadable checkpoint links in this repository. All four archives were located in the retained local bundle and their complete file SHA256 values matched models.json during the 30 November 2026 audit; no model was deserialized. Together they occupy 196,861,810 bytes (about 187.7 MiB). [External asset metadata](../provenance/external_assets.json) records byte lengths and retained identities; the [reproduction guide](instructor_reproduction.md) describes delivery and conditional execution.

## Checkpoint Integrity and Verification Scope

The initial audit checked sanitized archive hashes by reading bytes. A separately authorized CPU check then loaded Combat V1 and all three Card roots successfully through `run_agent.py --verify-models`, including its interface, architecture, tensor and provenance checks. Original and sanitized archive hashes differ because sanitization removed identified workstation metadata; original archives were not reloaded or compared in this audit. A root-1 demonstration passed at two card decisions, not a complete episode or all-root gameplay evaluation.

The strategy-controller configuration has both its original SHA256 and a derived raw-byte SHA256 following LF normalization. This records a source-formatting change, not a change to the decoded strategy settings, model, rewards, action definitions, or optimization logic.

## Requirements for Agent Execution

The [frozen launcher](../run_agent.py) expects matching checkpoint files and exact external reference data identified by [`frozen_source.json`](../frozen_source.json). Missing or mismatched inputs cause verification to fail rather than being treated as successful inference.

Having the source code and `models.json` alone is insufficient to reproduce a live agent run. Fresh-install inference and historical training reproduction have not been verified from the public repository alone. See [reproducibility](reproducibility.md), [environment](environment.md), and [external inputs](external_inputs.md) for the remaining requirements.
