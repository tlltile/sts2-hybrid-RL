"""Verify core repository layout, checkpoint metadata, and saved statistical artifacts."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_DIRS = [
    "sts2_env",
    "scripts",
    "experiments",
    "reproducibility/saved_statistics",
    "reporting",
    "configurations",
    "docs",
    "report",
    "tests",
]

REQUIRED_FILES = [
    "README.md",
    "pyproject.toml",
    "requirements-frozen.txt",
    "models.json",
    "reproduce_results.py",
    "run_agent.py",
    "tools/reproduce_statistics.py",
    "tools/static_dependencies.py",
    "tools/checkpoints.py",
    "reproducibility/saved_statistics/reproduce.py",
    "reproducibility/saved_statistics/artifact_manifest.json",
]


def main():
    missing_dirs = [d for d in REQUIRED_DIRS if not (ROOT / d).is_dir()]
    missing_files = [f for f in REQUIRED_FILES if not (ROOT / f).is_file()]
    if missing_dirs or missing_files:
        raise FileNotFoundError(f"Missing dirs={missing_dirs}, files={missing_files}")

    models = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "reproducibility/saved_statistics/artifact_manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "status": "PASS",
        "verified_directories": len(REQUIRED_DIRS),
        "verified_core_files": len(REQUIRED_FILES),
        "registered_checkpoints": len(models.get("models", models)),
        "saved_statistics_artifacts": len(manifest.get("artifacts", manifest)),
    }, indent=2))


if __name__ == "__main__":
    main()
