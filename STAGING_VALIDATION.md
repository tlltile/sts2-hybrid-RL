# Phase 1 staging validation

Date: 30 November 2026. **Tier 1 complete source prepared; Tier 2 saved statistics PASS. Tier 3 and public publication are NOT approved or verified.**

## Included scope

176 sts2_env files, all 64 research scripts, 186 source tests and 11 Phase 8 orchestration modules preserve the original package structure. All local Python import modules in this selection exist under static analysis (429 parsed Python files including launch/statistics helpers). This checks paths/syntax, not execution or runtime resources.

The derived pyproject includes scripts/Phase 8 namespace discovery and all 11 JSON/HTML package-data resources. No project import, pytest collection, fixture run, simulator execution, dependency installation or model loading was performed.

Scientific Python ASTs and decoded source JSON match originals. The only research Python AST difference is replacement of a workstation-specific prose link in the historical preservation script. Models/configuration metadata records the raw strategy-config hash after LF normalization; original bindings and archive/tensor identities remain recorded. Runtime equivalence of normalized source is not claimed.

## Saved-statistics checks

| Check | Outcome |
|---|---|
| Standard-library tools/reproduce_statistics.py | PASS; exact evidence integrity enabled, 20 bound files |
| Compact release/phase9c_v1/reproduce.py | PASS; repaired LF/CRLF-derived export metadata |
| Optional NumPy reproduce_results.py | PASS using the existing recorded NumPy runtime; no simulator import |
| tools/static_dependencies.py | PASS; 429 files, no missing local import modules |
| Scientific results | HP +4.0278 pp; card counts 10/2/8 vs 4/4; exact McNemar/Holm unchanged; diversity 33/384 vs 27/384 and unchanged interval |
| Training diagnostics | All roots and 32 updates; 2,048 episodes/root; undefined root-2 EV remains at 4, 6, 30 |
| Phase 7H conditional intervals | Explicitly retained by standard-library tool; optional NumPy driver reproduces original saved-outcome resamples |
| Git tree/archive and autocrlf checkout | PASS; exact Git tree/archive and autocrlf checkout, no commit |

Tools ran from outside the repository current directory, resolving evidence relative to their own paths. No integrity gate was bypassed. Original historical manifests/evidence are unchanged. The current public GitHub repository was not touched.

## Security, content and documentation

No common credential/private-key pattern matches were detected in the reviewed text. The only drive-path match in the proposed source is a synthetic test string, tests/test_overnight_hp_training.py:305 (C:/project with spaces); it is not a real workstation home. This is a bounded scan, not a guarantee about arbitrary encoded secrets or binary payloads.

The repository contains no policy binaries, .git/history, environments, caches, raw output trees, decompiled C#, DLL/PCK/game assets or private origin/RNG ledgers. All four final weights and selected access-dependent inputs are separate instructor candidates. No raw external reference corpus or generated cache was copied.

Local Markdown links, Quick Start script paths, declared package data and explicit inclusion membership are checked. The unchanged Revision 3 PDF/source/figures include their original course contact and already-disclosed illustrative origins. Origin-linked original evidence and workstation source indexes are segregated in the original instructor reporting ZIP.

## Preservation and limits

Consumed source/evidence/checkpoint inputs are SHA256-checked against their initial reads. All 64 entries in the authoritative Revision 3 delivery manifest are checked unchanged. No original workspace file is intentionally edited; all writes target this new staging area or temporary packaging locations.

Unresolved: full upstream-derived source public redistribution scope; game-derived schema/reference and weights permissions; authorized instructor access; fresh runtime install/symbol/dynamic-resource checks; live inference and historical-training prerequisites. Academic-use permission is not represented as a public redistribution license.

No training, gameplay, replay, assessment, origin allocation, policy loading, model tuning, Git commit, push or publication occurred. Git packaging uses temporary tree objects and an explicit file list, with no commit or remote. Final artifact hashes and exact archive validation outputs live in the sibling validation directory.
