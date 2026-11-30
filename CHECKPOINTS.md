# Checkpoint availability and interfaces

No model binary is included in this public repository. Four final sanitized archives (Combat V1 and all three Card PPO roots) remain separate from the repository. Their availability and access conditions must be established separately. Original histories and optimizer checkpoints remain preserved in the research workspace.

| Role | Interface | Stated use |
|---|---|---|
| Frozen Combat V1 | 217 observations / 115 masked actions | Frozen during Card PPO comparisons; mixed-HP root 1 final archive |
| Card PPO roots 1, 2, 3 | 2,810 public values / 17 offer-position-or-Skip actions | All three predefined update-32 learners retained equally |
| Compact Combat M0/M1 | 482 values / 115 actions | Separate controlled experiment; never substituted for V1 |

[models.json](models.json) records paths, original and sanitized archive SHA256s, tensor identities, model configuration and historical runtime. Hashes of sanitized binaries were checked by file reading only; no archive was deserialized or policy loaded. Original and sanitized archive hashes differ because prior candidate sanitization removed identified workstation metadata. The non-gameplay checks do not independently reassert tensor equivalence by model loading.

The only additional derived model-metadata binding is the raw SHA256 of the strategy configuration after LF normalization; the original value is retained alongside it. Decoded JSON values are unchanged. No model, reward, action or optimization logic was modified.

The frozen launcher requires the exact reference Markdown and matching external metadata, described by frozen_source.json. It fails closed rather than silently treating missing references or checkpoints as a live-agent success. See [reproduction boundaries](REPRODUCIBILITY.md).
