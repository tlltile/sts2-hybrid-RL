# Semantic naming and historical identifiers

Active simulator, learner and origin-diversity modules already use functional names. This map classifies every phase-named file present at the reviewed baseline: 10 test modules are renamed; 9 launcher-pinned scripts, one source-bound test fixture and 12 immutable evidence files are retained. No obsolete active alias was found to remove.

## RENAME: active tests

Only paths and test-fixture imports change. Test logic, scientific implementations, method names and protocol constants remain intact. [Reversible records](../provenance/semantic_migration.json) bind both file versions to the reviewed c3550f6 baseline. Migration verification independently compares restored bytes with Git objects.

| Original path | Descriptive current path |
|---|---|
| tests/test_phase5_evaluation.py | [tests/test_act1_baseline_evaluation.py](../tests/test_act1_baseline_evaluation.py) |
| tests/test_phase8d2_contracts.py | [tests/test_origin_diversity_contracts.py](../tests/test_origin_diversity_contracts.py) |
| tests/test_phase8d3_launcher.py | [tests/test_origin_diversity_training.py](../tests/test_origin_diversity_training.py) |
| tests/test_phase8e2_contracts.py | [tests/test_origin_diversity_recovery_contracts.py](../tests/test_origin_diversity_recovery_contracts.py) |
| tests/test_phase8e3_recovery.py | [tests/test_origin_diversity_recovery.py](../tests/test_origin_diversity_recovery.py) |
| tests/test_phase8e5_combat_admission.py | [tests/test_origin_diversity_combat_admission.py](../tests/test_origin_diversity_combat_admission.py) |
| tests/test_phase8e6_replacement_wave.py | [tests/test_origin_diversity_replacement_wave.py](../tests/test_origin_diversity_replacement_wave.py) |
| tests/test_phase_s2c1_event_blockers.py | [tests/test_strategy_event_blockers.py](../tests/test_strategy_event_blockers.py) |
| tests/test_phase_s2d_matched_runner.py | [tests/test_strategy_matched_runner.py](../tests/test_strategy_matched_runner.py) |
| tests/test_phase_s2f_readiness.py | [tests/test_strategy_corrected_readiness.py](../tests/test_strategy_corrected_readiness.py) |

The migration runner's selected classes and excluded classes use the new module names. Tests importing other test fixtures use the new paths. No old-name compatibility Python wrappers are introduced.

## RETAIN WITH EXPLANATION: source-bound entry points

These script bytes/pathnames are among the launcher's frozen source inputs and are referenced by historical protocols. Renaming them would require more than navigation cleanup and would disturb validated identities. Use their study labels below; do not execute them as fresh experiment recipes without original protocol inputs.

| Retained path | Functional responsibility |
|---|---|
| [scripts/phase5_corrected_evaluation.py](../scripts/phase5_corrected_evaluation.py) | Corrected relic-lifecycle evaluation protocol |
| [scripts/phase5_evaluation.py](../scripts/phase5_evaluation.py) | Historical Act 1 hybrid baseline evaluation and provenance helpers |
| [scripts/phase5_final_gate.py](../scripts/phase5_final_gate.py) | Historical final-assessment readiness and source/evidence gate |
| [scripts/phase5_generalization_report.py](../scripts/phase5_generalization_report.py) | Combat/full-run generalization reporting |
| [scripts/phase5_report_scanner_gate.py](../scripts/phase5_report_scanner_gate.py) | Validation gate for retained reporting/scanner inputs |
| [scripts/phase5_scanner_original.py](../scripts/phase5_scanner_original.py) | Original metadata/origin scanner used by historical evaluation |
| [scripts/phase5b_corrected_diagnostics.py](../scripts/phase5b_corrected_diagnostics.py) | Bounded diagnostics under corrected relic semantics |
| [scripts/phase_s2d_readiness.py](../scripts/phase_s2d_readiness.py) | Four-arm matched strategic-controller readiness |
| [scripts/phase_s2f_readiness.py](../scripts/phase_s2f_readiness.py) | Corrected semantic-reward four-arm readiness |

The event fixture [tests/test_phase_s2c_event_coverage.py](../tests/test_phase_s2c_event_coverage.py) is also RETAIN WITH EXPLANATION: the frozen scripts/phase_s2f_readiness.py imports it. Its candidate rename was rejected by independent static analysis and reverted rather than altering a pinned script or introducing a compatibility wrapper.

## RETAIN WITH EXPLANATION: immutable evidence

All paths below are under reproducibility/saved_statistics/data/. Their filenames, contents and JSON/CSV/statistical keys are hash-bound research evidence. Renaming them supplies little benefit and would rewrite multiple provenance consumers.

| Retained filename | Study / evidence |
|---|---|
| [phase5.json](../reproducibility/saved_statistics/data/phase5.json) | Historical Act 1 endpoint summary |
| [phase6r_learning.csv](../reproducibility/saved_statistics/data/phase6r_learning.csv) | Compact Combat learning measurements |
| [phase6r_panels.csv](../reproducibility/saved_statistics/data/phase6r_panels.csv) | Compact Combat controlled final/baseline panels |
| [phase7h_arms.csv](../reproducibility/saved_statistics/data/phase7h_arms.csv) | Independent Card PPO / Fixed / Uniform arm summaries |
| [phase7h_clear_vectors.json](../reproducibility/saved_statistics/data/phase7h_clear_vectors.json) | Aligned anonymous independent-assessment clear vectors |
| [phase7h_paired.csv](../reproducibility/saved_statistics/data/phase7h_paired.csv) | Independent Card PPO paired tests and Holm correction |
| [phase7h_root_mean_sensitivity.csv](../reproducibility/saved_statistics/data/phase7h_root_mean_sensitivity.csv) | Equal-root uncertainty and conditional-origin intervals |
| [phase8_condition_metrics.csv](../reproducibility/saved_statistics/data/phase8_condition_metrics.csv) | Origin-diversity condition-level metrics |
| [phase8_joint_histogram.json](../reproducibility/saved_statistics/data/phase8_joint_histogram.json) | Shared-origin histogram for diversity resampling |
| [phase8_root_metrics.csv](../reproducibility/saved_statistics/data/phase8_root_metrics.csv) | Origin-diversity root/update metrics |
| [phase8_update32_joint.json](../reproducibility/saved_statistics/data/phase8_update32_joint.json) | Diversity endpoint joint-origin estimate/interval |
| [phase8_update32_paired.csv](../reproducibility/saved_statistics/data/phase8_update32_paired.csv) | Diversity endpoint paired contrasts |

## Protocol vocabulary

| Retained identifier/group | Meaning |
|---|---|
| Phase5 / Phase5B | Historical Act 1 baseline and corrected relic diagnostics; protocols are not interchangeable |
| Phase6 / Phase6R / Phase6R3 | Public/structured combat representation and the controlled Compact Combat study; R3 identifies its versioned experimental protocol |
| Phase7 / Phase7B–F | Card interface, support/reliability checks, preparation and finite-identity diagnostics; B/C/D/E/F suffixes identify distinct contracts |
| Phase7D3 / Phase7E2/E3 / Phase7F3/F10 | Specific card-coverage, smoke/scratch preparation and finite-identity protocol revisions; preserved where source-bound |
| Phase7G / Phase7G1 | Three-root scratch Card PPO training and its fixed training/development contract |
| Phase7H | Independent Card PPO assessment against Fixed and Uniform |
| Phase8 / Phase8D / Phase8E6 | Training-origin diversity, development-reuse contracts and the replacement evaluation wave |
| Phase9C | Original saved-statistics export, now under reproducibility/saved_statistics/; original manifest retained in provenance/ |
| S2C / S2C1 | Strategic event coverage and event-blocker fixtures |
| S2D | Original matched four-arm strategy evaluation/readiness |
| S2E / S2F | Corrected integration/reward dispatch and subsequent readiness/evaluation protocol |

Earlier phase-named directories were already physically migrated. Their exact mapping remains in [repository_map.md](repository_map.md) and provenance/path_migration.json; this task does not repeat that migration. Generic simulator phases are state-machine phases, not research chronology.

Historical capability/authorization strings in source-bound training and admission helpers encode owner, population and no-reuse contracts. They are retained scientific protocol identities, not instructions to seek approval from a previous conversation. New runs need explicit configurations and fresh permitted populations, never reconstructed personal discussions.

## REMOVE: obsolete aliases

None were removed in this integration: no redundant phase-named active compatibility module remained. The four small root Markdown redirects (CHECKPOINTS, REPRODUCIBILITY, RESULTS and SOURCE_INCLUSION_MANIFEST) are retained because the frozen appendix names those paths. They lead readers to current guides and have a concrete archival consumer.

Run `python -I -B tools/verify_migration.py --git-baseline` for both the original 29-file proof and the 10-file semantic test migration. See [validation](validation.md) for the reviewed non-gameplay selectors and unrun fixtures.
