# Validation scope

The supported non-gameplay checks are:

    python -I -B tools/reproduce_statistics.py
    python -I -B tools/verify_package.py
    python -I -B tools/static_dependencies.py

They reconstruct saved statistics with evidence integrity enabled, verify the current publication inventory and inspect Python syntax/local import-module paths. They do not import the simulator, collect tests, load policies or establish runtime compatibility.

## Evidence and byte integrity

The statistics manifest binds 20 script/data files. Derived text uses UTF-8/LF; frozen report files preserve original bytes. Git content conversion is disabled by .gitattributes. EXPORT_MANIFEST.json binds current published files except itself, avoiding a self-hash cycle.

The final report is [EE6885_Final_Report.pdf](report/EE6885_Final_Report.pdf), SHA256:

    2000937fe86e3f93fda7799ec85c3ca8cf8bf6e9e2d09dac9d63a0540aca1334

The renamed PDF has identical content to authoritative Revision 3.

## Historical records

[STAGING_VALIDATION.md](STAGING_VALIDATION.md) is an unchanged, dated preparation receipt. Its publication/access status and local preparation directories describe that historical step, not the status of this published repository.

Source inventory labels such as local-candidate, instructor and generated identify historical source locations. Original source hashes, lineage, protocol labels, historical access assessments and pre-push integration records remain preserved. Current paths and documentation bindings are maintained in derived inventory metadata. Experimental phase numbers describe research protocols.

## Scientific and runtime limits

All three Card PPO roots and inconclusive paired findings remain intact. Saved statistics do not establish full gameplay reproduction. Public checkpoints and exact external references are absent; fresh-install training/inference is unverified. See [reproducibility](REPRODUCIBILITY.md).
