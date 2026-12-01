# Final checkpoints and delivery

[models.json](../models.json) is the authoritative archive identity record. All predefined Card roots are retained equally; no best root is selected from assessment results.

| Asset / local path | Interface | Role |
|---|---|---|
| checkpoints/combat_v1.zip | 217 observations / 115 masked actions | Frozen Combat V1; mixed-HP root-1 final policy |
| checkpoints/card_root_1.pt | 2,810 values / 17 actions | Card root 1, update 32 |
| checkpoints/card_root_2.pt | Same Card interface | Card root 2, update 32 |
| checkpoints/card_root_3.pt | Same Card interface | Card root 3, update 32 |

Compact M0/M1 have a different 482-input interface and do not replace V1. The four archives total 196,861,810 bytes (about 187.7 MiB). Original/sanitized hashes, Card tensor identities, architecture and training-manifest identity remain recorded. [External metadata](../provenance/external_assets.json) preserves sizes and historical source identities.

## Publication state

The intended tag is **v1.0.0-course-final**, title **STS2 Hybrid RL Agent — Final Research Checkpoints**. The four unchanged archives and SHA256SUMS are prepared locally for review, with no upload. The tag must resolve to the reviewed source commit recorded in the local Release plan. Setup utilities create no tag or Release.

The existing path-sanitized archives are not inference-only: Combat contains optimizer state; Card files contain optimizer/RNG state and an owner registry. They must not be uploaded under an optimizer-free/private-ledger-free publication policy. A separately reviewed inference export would need new archive hashes, compatible loading and tensor/behavior checks while preserving originals. No checkpoint bytes or models.json identities are changed here.

## Verify supplied files

After placing all four archives in checkpoints/:

```powershell
python -I -B tools/checkpoints.py verify
```

Expected: PASS for all four files. This uses standard-library SHA256/length checks without deserialization. Existing mismatched files are never overwritten.

Once a reviewed Release actually exists:

```powershell
python -I -B tools/checkpoints.py download
python -I -B tools/checkpoints.py verify
```

The downloader queries the exact tag through GitHub's [Release API](https://docs.github.com/en/rest/releases/releases#get-a-release-by-tag-name), uses returned attachment URLs, requires all four expected filenames/sizes, and checks bytes against models.json before installing them. It does not use latest. An unpublished/inaccessible tag is BLOCKED. The verify command uses no network.

With GitHub CLI installed, an equivalent future PowerShell download is:

```powershell
gh release download v1.0.0-course-final --repo tlltile/sts2-hybrid-RL --dir checkpoints --pattern combat_v1.zip --pattern card_root_1.pt --pattern card_root_2.pt --pattern card_root_3.pt --pattern SHA256SUMS.txt
python -I -B tools/checkpoints.py verify
```

Run only after publication and in a new checkpoints directory. Remote downloads remain untested until a Release exists. models.json, rather than an untrusted downloaded checksum list, supplies expected identities to the Python verifier.

## Loading scope

With the recorded runtime and exact reference Markdown installed:

```powershell
python -B run_agent.py --verify-models
```

All four models loaded on CPU and passed interface, Card architecture/tensor, Combat tensor and training-provenance checks. Original unsanitized archives were not reloaded. --root 1, --root 2 and --root 3 select predefined learners; model loading is not all-root gameplay evaluation.

Source checks precede loading, so exact Markdown is required even for --verify-models. See [reproduction](instructor_reproduction.md) and [reference setup](reference_setup.md). A bounded development demonstration passed; complete episodes, fresh runtime installation and historical retraining are separate validation levels.
