"""Parse source/import edges without importing the project or executing fixtures."""
from pathlib import Path
import ast
import json

ROOT = Path(__file__).resolve().parents[1]


def exists_module(name):
    rel = Path(*name.split("."))
    return (ROOT / rel.with_suffix(".py")).is_file() or (ROOT / rel).is_dir()


def inspect():
    files = [p for directory in ("sts2_env", "scripts", "tests", "experiments", "reproducibility", "tools") for p in (ROOT / directory).rglob("*.py")]
    files += [ROOT / name for name in ("run_agent.py", "card_reference_cache.py", "reproduce_results.py")]
    missing, parsed = [], 0
    external = set()
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        parsed += 1
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.level:
                    package = list(path.relative_to(ROOT).parent.parts)
                    package = package[:len(package) - node.level + 1]
                    names = [".".join(package + node.module.split("."))]
                else:
                    names = [node.module]
            for name in names:
                if name.split(".")[0] in ("sts2_env", "scripts", "tests", "experiments", "reproducibility", "phase8"):
                    if not exists_module(name):
                        missing.append(dict(path=path.relative_to(ROOT).as_posix(), line=node.lineno, module=name))
                else:
                    external.add(name.split(".")[0])
    return dict(parsed_python_files=parsed, missing_local_import_modules=missing,
                external_or_stdlib_roots=sorted(external),
                boundary="AST/module existence only. Does not prove symbols, dynamic imports, dependency installation or runtime resource availability.")


if __name__ == "__main__":
    result = inspect()
    print(json.dumps(result, indent=2))
    if result["missing_local_import_modules"]:
        raise SystemExit(1)
