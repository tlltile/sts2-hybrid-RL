# Repository Structure and Research Organization

This document provides an overview of the repository's functional organization, including agent implementations, experimental workflows, reproducibility tools, and research artifacts.

Historical source mappings and integrity records are retained to support traceability and reproducibility.

| Area | Responsibility |
|---|---|
| experiments/origin_diversity | Contracts, training/evaluation orchestration, constructor/event admission and authenticated recovery |
| reproducibility/saved_statistics | Standard-library analysis backend, current manifest and original saved inputs |
| provenance | Original source identities, immutable historical statistics manifest and explicit migration records |
| sts2_env | Inherited simulator and separate Combat/Card/Compact/strategy implementations |
| scripts | Research entry points and original version-specific protocol helpers |
| docs, report, reporting, tests, tools | Guides, academic artifacts, diagnostics, tests and stable checks |

## Independent preservation verification

[Migration records](../provenance/path_migration.json) pin the baseline commit, original/current SHA256s and reversible source-layout edits for all 29 moved files. Exact moves preserve bytes. Edited modules differ only by import/module/source-path references and launcher root depth.

    python -I -B tools/verify_migration.py --git-baseline

This independently compares restored originals with actual Git objects from baseline 12c0ee4c597eac1ec87d229ccdd2824f9f691480. Regenerated inventory hashes alone are not the preservation proof. Package integrity also runs file-only migration checks.

The same command also verifies the 10 descriptive test-module renames in [semantic_migration.json](../provenance/semantic_migration.json) against reviewed baseline c3550f6. The [semantic naming map](semantic_naming.md) classifies all retained opaque filenames and explains their studies, including one test fixture imported by a pinned script. This second proof does not modify the original 29-file migration records.

## Historical execution contracts remain strict

Original source hashes, owner ledgers, sealed manifests and checkpoint formats are not rewritten. Historical checks do not automatically accept migrated code or remapped hashes. Replaying an original sealed run requires its original Git checkout and external artifacts; current source is not a newly authorized continuation of those runs.

Exact restrictions include development_reuse.Authority.assert_live/authorize_plan source bindings; recovery_state authenticated_child_metadata/authenticate_parent bindings and fixed parent hashes; event_admission.EventCatalog.load original catalog/G1/owner hashes; combat_admission.CombatAuthority._verify_source_runtime immutable native source pins; and launcher snapshot membership/hash checks. These checks still fail closed.

A baseline normalization issue is explicit: the combat guard pins CRLF versions of run_manager.py, combat.py and rng.py, while public copies use LF. Production pins are unchanged. The drift test proves public bytes are rejected and validates its nominal fixture only after checking immutable original hashes.

The original statistics manifest remains exact at provenance/historical_statistics_manifest.json. Its current-path counterpart is reproducibility/saved_statistics/artifact_manifest.json; saved data and result computation are unchanged.

## Historical Source Mapping

| Original path | Current path | Preservation |
|---|---|---|
| phase8/__init__.py | experiments/origin_diversity/__init__.py | exact |
| phase8/combat_admission_v1.py | experiments/origin_diversity/combat_admission.py | mechanical-source-migration |
| phase8/development_evaluator_v1.py | experiments/origin_diversity/evaluation.py | mechanical-source-migration |
| phase8/development_reuse_v1.py | experiments/origin_diversity/development_reuse.py | mechanical-source-migration |
| phase8/development_wave_v2.py | experiments/origin_diversity/development_wave.py | mechanical-source-migration |
| phase8/diversity_contract_v1.py | experiments/origin_diversity/contracts.py | exact |
| phase8/diversity_launcher_v1.py | experiments/origin_diversity/training.py | mechanical-source-migration |
| phase8/event_admission_v2.py | experiments/origin_diversity/event_admission.py | mechanical-source-migration |
| phase8/recovery_launcher_v1.py | experiments/origin_diversity/recovery.py | mechanical-source-migration |
| phase8/recovery_state_v1.py | experiments/origin_diversity/recovery_state.py | mechanical-source-migration |
| phase8/replacement_wave_v1.py | experiments/origin_diversity/replacement_wave.py | mechanical-source-migration |
| release/phase9c_v1/artifact_manifest.json | provenance/historical_statistics_manifest.json | exact |
| release/phase9c_v1/data/hp_paired_by_hp.csv | reproducibility/saved_statistics/data/hp_paired_by_hp.csv | exact |
| release/phase9c_v1/data/hp_per_seed.csv | reproducibility/saved_statistics/data/hp_per_seed.csv | exact |
| release/phase9c_v1/data/learning_curve_mean.svg | reproducibility/saved_statistics/data/learning_curve_mean.svg | exact |
| release/phase9c_v1/data/learning_curve_roots.svg | reproducibility/saved_statistics/data/learning_curve_roots.svg | exact |
| release/phase9c_v1/data/phase5.json | reproducibility/saved_statistics/data/phase5.json | exact |
| release/phase9c_v1/data/phase6r_learning.csv | reproducibility/saved_statistics/data/phase6r_learning.csv | exact |
| release/phase9c_v1/data/phase6r_panels.csv | reproducibility/saved_statistics/data/phase6r_panels.csv | exact |
| release/phase9c_v1/data/phase7h_arms.csv | reproducibility/saved_statistics/data/phase7h_arms.csv | exact |
| release/phase9c_v1/data/phase7h_clear_vectors.json | reproducibility/saved_statistics/data/phase7h_clear_vectors.json | exact |
| release/phase9c_v1/data/phase7h_paired.csv | reproducibility/saved_statistics/data/phase7h_paired.csv | exact |
| release/phase9c_v1/data/phase7h_root_mean_sensitivity.csv | reproducibility/saved_statistics/data/phase7h_root_mean_sensitivity.csv | exact |
| release/phase9c_v1/data/phase8_condition_metrics.csv | reproducibility/saved_statistics/data/phase8_condition_metrics.csv | exact |
| release/phase9c_v1/data/phase8_joint_histogram.json | reproducibility/saved_statistics/data/phase8_joint_histogram.json | exact |
| release/phase9c_v1/data/phase8_root_metrics.csv | reproducibility/saved_statistics/data/phase8_root_metrics.csv | exact |
| release/phase9c_v1/data/phase8_update32_joint.json | reproducibility/saved_statistics/data/phase8_update32_joint.json | exact |
| release/phase9c_v1/data/phase8_update32_paired.csv | reproducibility/saved_statistics/data/phase8_update32_paired.csv | exact |
| release/phase9c_v1/reproduce.py | reproducibility/saved_statistics/reproduce.py | exact |

The former lazy alias initializer was removed; the relocated package now contains the real modules. Imports, module CLI strings, launcher repository-root discovery, source-path references in new protocol construction, test imports/fixtures and package discovery use current locations.

Evidence file basenames and JSON/CSV/statistical keys retain scientific identifiers. No phase-named directories remain. Active tests now use descriptive names; launcher-pinned phase5/S2D/S2F script paths and protocol constants retain distinct historical source identities.
