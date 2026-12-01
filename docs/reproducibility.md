# Reproducibility

Five distinct levels are source inspection, saved-statistics recalculation, checkpoint loading, hybrid-agent execution, and historical experiment reproduction. The first two work from public materials; the other three have additional requirements. See the [execution guide](instructor_reproduction.md) for commands and expected outputs.

Source inspection and saved-statistics reproduction are supported by the public repository. Public inference-only checkpoints are available from the tagged GitHub Release. Full agent execution additionally requires exact external game references and a compatible runtime; historical training reproduction requires complete checkpoint/optimizer state and experiment-specific resources not distributed here.

## Tier 1: Source Code and Implementation Inspection

The complete sts2_env structure, all project scripts, diversity orchestration and tests are retained. Source-level tests are included for inspection, but most require dependencies or fixtures beyond the supported non-gameplay checks; focused synthetic interface/metadata tests are described in validation.md. Some require native fixtures, external references or historical protocol artifacts. Static import-module existence does not establish runtime symbol, resource or platform compatibility.

The [contracts guide](architecture.md) and [source inventory](source_provenance.md) identify implementations, direct imports, lineage and execution limitations. No fake environment stubs were introduced.

## Tier 2: Saved-Statistics Reproduction

The primary command is listed in the [README](../README.md). Python 3.12 and its standard library suffice for tools/reproduce_statistics.py, the compact verifier, package hashing and static analysis. No project module is imported. File locations are resolved from script paths, so saved-statistics execution also works from an unrelated current directory.

The optional NumPy-only workflow is:

    python -I -B reproduce_results.py

It requires NumPy. It recomputes the three core tables, Wilson intervals, paired tests and the original conditional analysis resamples. It does not load a model or start native simulation. The standard-library workflow retains Phase 7H intervals with an explicit label instead.

reproducibility/saved_statistics/artifact_manifest.json pins the exact 20 exported script/data files. All derived text uses UTF-8 without BOM and LF; immutable report artifacts retain original bytes. .gitattributes disables Git content conversion for every exported path. Hashes and byte lengths refer to the derived export, not the original historical files. Provenance inventories retain original SHA256s. Integrity checks are enabled in every advertised statistics command.

## Tier 3: Agent Execution Prerequisites

run_agent.py and card_reference_cache.py are retained launch/reference helpers. The [execution guide](instructor_reproduction.md) supplies a conditional recipe. run_agent.py --verify-models loads policies and passed a CPU check for all four final models. Source verification requires exact reference Markdown before weights load. Default seed 42 needs no withheld development allowlist; non-default seeds do.

Live execution requires the four checkpoints listed in [`models.json`](../models.json), the matching `docs/CARDS_REFERENCE.md` and reference corpus/cache, and a compatible runtime from [environment](environment.md). Some historical protocols also require experiment-specific manifests and evaluation inputs that are not included here. Public derivatives contain only policy state, exact architecture/interface metadata and minimal parent provenance. Original complete archive identities remain intact; explicit dual-format loading accepts only known recorded hashes.

[Reference setup](reference_setup.md) regenerates the pinned Markdown and typed cache from matching local Card/CardPools files. The cache contains 579 rows of 23 static fields; it replaces runtime base-metadata parsing, not source-audit utilities. Game-source/cache redistribution is not established. [Checkpoint delivery](checkpoints.md) distinguishes the verified public inference derivatives from original private training archives and the already published inference-only model Release.

The launcher retains native endpoint and source checks. Its exported source pins and strategy-config raw-byte hash were rebound after LF-only normalization; original pins are documented. Policy tensors, model archives and algorithms were not changed. The root-1 seed-42 CPU demonstration executed two legal card decisions and 46 native decisions, ending at demo_cutoff (floor 3, HP 53). This verifies that bounded integration path, not complete-episode or historical-run equivalence.

The packaging-only `pyproject.toml` pin was subsequently repaired to match the migrated package layout. `derived_export.publication_rebindings` retains its original hash and Git commit alongside the current hash and reason. The original snapshot identity remains historical; no simulator/policy pin or sealed historical execution guard is changed. Package verification now checks every available launcher-pinned file as well as the export inventory.

## Historical Training and Experiment Provenance

Training entry points and orchestration exist under `scripts/` and `experiments/origin_diversity/`. Exact historical reruns require the original experiment manifests, reference inputs, model and optimizer states, and evaluation protocol records. The source repository alone does not reconstruct those runs.

Saved-statistics validation performs no training, gameplay, evaluation, replay, policy loading or origin allocation. [External inputs](external_inputs.md) describes the additional runtime resources.

Active diversity source is under experiments/origin_diversity/ and statistics under reproducibility/saved_statistics/. [Migration verification](repository_map.md) independently compares source and data with the original Git baseline. Original sealed source hashes are not rebound. Historical continuations require their original checkout and artifacts, including exact line-ending-sensitive native source pins. Current CLI help/import checks do not validate those unavailable run prerequisites.
