# Checkpoints, inference format and delivery

[models.json](../models.json) keeps two explicit identity sets: the original flat Combat/Card fields identify complete historical archives; public_inference identifies the new tensor-only derivatives. New archive hashes are never presented as original training hashes. All three predefined Card roots are retained equally.

| Public asset / local path | Format | Interface / role | Bytes |
|---|---|---|---:|
| checkpoints/combat_v1.zip | sts2-combat-inference-1 | Frozen Combat V1; 217 observations / 115 masked actions | 1,097,151 |
| checkpoints/card_root_1.pt | sts2-card-inference-1 | Card root 1, update 32; 2,810 values / 17 actions | 153,825 |
| checkpoints/card_root_2.pt | Same Card format | Predefined root 2, same interface | 153,825 |
| checkpoints/card_root_3.pt | Same Card format | Predefined root 3, same interface | 153,825 |

Total public model bytes: **1,558,626**. Complete historical archives total 196,861,810 bytes and remain unchanged. Compact M0/M1 use a separate 482-input interface and do not replace Combat V1. All archive/tensor hashes and parent links are in models.json; [external metadata](../provenance/external_assets.json) preserves historical and derivative records separately.

## Exactly what the public artifacts contain

Each public file is a PyTorch tensor ZIP containing only seven top-level fields: format, role, architecture, interface, policy, policy_sha256 and provenance. Loading uses torch.load(weights_only=True) after archive SHA256/size verification. No serialized policy class, executable cloudpickle payload or optimizer is needed. **combat_v1.zip is a tensor-only ZIP, not an SB3 algorithm-save ZIP**; use the repository loader rather than MaskablePPO.load directly.

| Complete archive content | Public derivative |
|---|---|
| Combat policy tensors | Every parameter preserved exactly; names/dtypes/shapes verified |
| Combat pickled spaces/classes/schedules and PPO recovery data | Explicit Box/Discrete spaces, Tanh/FlattenExtractor/network settings; fixed implementation class |
| Combat optimizer state and last-rollout/counters | Excluded |
| Card policy parameters and run_scale/offer_scale buffers | Every named tensor preserved exactly |
| Card architecture/schema and root/update identity | Preserved and strictly checked |
| Card optimizer, action/minibatch RNG, run_state/owner registry and broader training metadata | Excluded |
| Historical checkpoint identity | parent_archive_sha256 links the verified complete archive; training_archive_sha256 records the original training checkpoint SHA256 |
| Card training provenance | Only training-manifest SHA256, root and update retained |

The generic public tensor digest includes names, dtype, shape and exact bytes. Card digests equal the existing Card policy digests. Combat additionally passes the unchanged historical frozen-policy digest check; that older digest uses a different names/bytes convention and is not an archive hash.

Public Combat loading constructs the original MaskableActorCriticPolicy settings with an inert optimizer placeholder, then loads strict policy state. The adapter delegates predict to that policy; it has no training/recovery API. Card construction uses the unchanged CardActorCritic and its schema. Both are placed in evaluation mode with gradients disabled. Sampling RNG belongs to the caller; no training RNG continuation is restored.

## Verify and download

After supplying the four public files:

```powershell
python -I -B tools/checkpoints.py verify
python -B run_agent.py --verify-models --model-format public
```

Byte verification uses only the standard library and defaults to public_inference identities. Model verification needs the recorded runtime and exact source/reference Markdown. It verifies archive identity, interface, architecture, tensor state and parent provenance before accepting a model.

Download from the published [v1.0.0-course-final Release](https://github.com/tlltile/sts2-hybrid-RL/releases/tag/v1.0.0-course-final):

```powershell
python -I -B tools/checkpoints.py download
python -I -B tools/checkpoints.py verify
```

The [GitHub Release API](https://docs.github.com/en/rest/releases/releases#get-a-release-by-tag-name) supplies actual attachment URLs for the exact configured tag; the utility does not invent a working download URL or use latest. Missing/unpublished releases fail clearly. Hash/size checks precede exclusive installation; existing mismatched files are never overwritten. No tag, upload or Release is created by these commands.

Alternatively, use GitHub CLI to download the published attachments:

```powershell
gh release download v1.0.0-course-final --repo tlltile/sts2-hybrid-RL --dir checkpoints --pattern combat_v1.zip --pattern card_root_1.pt --pattern card_root_2.pt --pattern card_root_3.pt --pattern SHA256SUMS.txt
python -I -B tools/checkpoints.py verify
```

## Historical compatibility

run_agent.py accepts --model-format public, historical or auto. Public/historical explicitly require their recorded archive hashes; auto accepts either exact known identity. Unknown archives are rejected before deserialization. Historical loading follows the original verified loading path, including tensor/provenance checks; originals are not converted in place.

To use a separate private complete-checkpoint directory:

```powershell
python -I -B tools/checkpoints.py verify --historical --directory '<complete-checkpoint-directory>'
python -B run_agent.py --verify-models --model-format historical --checkpoint-directory '<complete-checkpoint-directory>'
```

The download utility never downloads historical training archives. The retained file names can be the same across separate directories, so use explicit --model-format public for a public-distribution check.

## Export and validation scope

The reproducible local export command requires a new output directory:

```powershell
python -I -B tools/export_inference_models.py --source-directory '<complete-checkpoint-directory>' --output '<new-output-directory>'
```

It verifies all four parent hashes before loading, clones only policy storage, and writes derivative identities/checksums without changing source files or model metadata automatically. For any future model export, review new artifact metadata and a new release target separately; the published `v1.0.0-course-final` artifact identities must remain unchanged.

All 78 named parameter/buffer tensors match exactly. On eight captured Combat observations and two Card observations per root, masked logits/probabilities, values, deterministic choices and controlled-RNG samples matched with zero numerical tolerance. The authorized public root-1 seed-42 cache demonstration exactly repeated the original reported trajectory. This is not complete-episode/all-root gameplay or historical retraining. Fresh complete-runtime installation and external reference availability remain separate limitations.

The four inference derivatives are the model attachments for the [v1.0.0-course-final Release](https://github.com/tlltile/sts2-hybrid-RL/releases/tag/v1.0.0-course-final). Its annotated tag identifies the reviewed source commit; SHA256SUMS.txt lists the four archive hashes. No raw game source, reference cache/Markdown or private training ledger is a Release asset. These are frozen research models, without a compatibility guarantee for current Steam builds. See [reproduction](instructor_reproduction.md) and [reference setup](reference_setup.md).
