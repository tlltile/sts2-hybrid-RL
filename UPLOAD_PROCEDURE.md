# Proposed final commit/upload procedure — NOT executed

1. Review only the repository subtree and its source inventory. Treat instructor-access-only, validation, temporary Git data and all research history as outside the upload.
2. Resolve the permission/access decisions in [SUBMISSION_READINESS](SUBMISSION_READINESS.md). Do not publish inherited/game-derived source merely because it is staged.
3. Re-run the README's saved-statistics, package-integrity and static-analysis commands on a fresh extraction of the proposed archive.
4. In a separately authorized future action, prepare a clean checkout targeting tlltile/sts2-hybrid-RL. Confirm that remote explicitly; the research checkout's origin points upstream.
5. Apply .gitattributes before staging. Use the explicit file list in EXPORT_MANIFEST.json plus that manifest, not broad addition from the research directory. Check the diff, secret/path scan and file-size list.
6. Verify an actual Git tree/archive with exactly those files. The local Phase 1 helper creates tree objects and archives using explicit cache entries, with **no commit and no remote**.
7. Only after user review/authorization, create the proposed commit and push. Neither action occurs in this phase.
8. Retain frozen report/results and all three roots. Keep the precise Tier 2/Tier 3 distinction in the public README.

No upload command or workflow has been executed. The supplied archive is a review artifact, not an authorized public release.
