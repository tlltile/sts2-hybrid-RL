# Reproducibility boundaries

# Reproducibility

This repository supports three levels of reproducibility: source-code inspection, reconstruction of published statistics, and conditional execution of the trained agent.

Source inspection and saved-statistics reproduction are supported by the public repository. Full agent execution and historical training reproduction require additional checkpoints, reference data, and experiment-specific resources that are not included in this release.

## Tier 1: complete source inspection

The complete sts2_env structure, all project scripts, diversity orchestration and tests are retained. Source-level tests are included for inspection, but most require dependencies or fixtures beyond the supported non-gameplay checks; focused synthetic interface/metadata tests are described in validation.md. Some require native fixtures, external references or historical protocol artifacts. Static import-module existence does not establish runtime symbol, resource or platform compatibility.

The [contracts guide](architecture.md) and [source inventory](source_provenance.md) identify implementations, direct imports, lineage and execution limitations. No fake environment stubs were introduced.

## Tier 2: supported independently of the simulator

The primary command is listed in the [README](../README.md). Python 3.12 and its standard library suffice for tools/reproduce_statistics.py, the compact verifier, package hashing and static analysis. No project module is imported. File locations are resolved from script paths, so saved-statistics execution also works from an unrelated current directory.

The optional NumPy-only workflow is:

    python -I -B reproduce_results.py

It requires NumPy. It recomputes the three core tables, Wilson intervals, paired tests and the original conditional analysis resamples. It does not load a model or start native simulation. The standard-library workflow retains Phase 7H intervals with an explicit label instead.

reproducibility/saved_statistics/artifact_manifest.json pins the exact 20 exported script/data files. All derived text uses UTF-8 without BOM and LF; immutable report artifacts retain original bytes. .gitattributes disables Git content conversion for every exported path. Hashes and byte lengths refer to the derived export, not the original historical files. Provenance inventories retain original SHA256s. Integrity checks are enabled in every advertised statistics command.

## Tier 3: live execution prerequisites

run_agent.py and card_reference_cache.py are retained launch/reference helpers. They are not Quick Start commands in this package. In particular, run_agent.py --verify-models loads policies and was **not executed**.

Live execution requires all of the following:

1. The four final sanitized weights at the paths in models.json.
2. The exact required docs/CARDS_REFERENCE.md bytes and the hash-pinned 579-record reference corpus or qualified local cache. Raw C# files and generated cache are excluded.
3. The matching Python/platform/runtime from [ENVIRONMENT](environment.md).
4. Applicable upstream/game-data/weights permission for the intended access scope.
5. A separately authorized runtime check on an allowed development case; no reopened final panel.
6. For non-default developer cases, the withheld development allowlist and corresponding authorization. No private allocation ledger is published here.

The launcher retains native endpoint and source checks. Its exported source pins and strategy-config raw-byte hash were rebound after LF-only normalization; original pins are documented. Policy tensors, model archives and algorithms were not changed. Inference equivalence of these derived bytes is not asserted without a runtime check.

## Historical Training and Experiment Provenance

Training entry points and orchestration exist under scripts/ and experiments/origin_diversity/. They still require original per-study manifests, role ledgers, reference inputs, checkpoints/optimizer state and fresh authorized protocols. Consumed original manifests and protected/opened panels are not new-training recipes. The inference source snapshot does not establish exact historical rerun equivalence.

Saved-statistics validation performs no training, gameplay, evaluation, replay, policy loading or origin allocation. The [withheld-content register](external_inputs.md) describes missing access prerequisites.

Active diversity source is under experiments/origin_diversity/ and statistics under reproducibility/saved_statistics/. [Migration verification](repository_map.md) independently compares source and data with the original Git baseline. Original sealed source hashes are not rebound. Historical continuations require their original checkout and artifacts, including exact line-ending-sensitive native source pins. Current CLI help/import checks do not validate those unavailable run prerequisites.
