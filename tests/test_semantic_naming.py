"""Descriptive test names preserve selectors, imports and reversible historical bytes."""
from pathlib import Path
import ast
import json
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SemanticNamingTests(unittest.TestCase):
    def test_reversible_migration_covers_all_ten_renames(self):
        proof = runpy.run_path(str(ROOT / "tools/verify_migration.py"))["verify"](ROOT)
        self.assertEqual(proof["verified_migrations"], 29)
        self.assertEqual(proof["verified_semantic_migrations"], 10)
        self.assertEqual({p.name for p in (ROOT / "tests").glob("test_phase*.py")},
                         {"test_phase_s2c_event_coverage.py"})

    def test_selected_and_excluded_classes_resolve_in_current_test_modules(self):
        scope = json.loads((ROOT / "provenance/migration_test_scope.json").read_text(encoding="utf-8"))
        for module, names in scope["selected_classes"].items():
            tree = ast.parse((ROOT / "tests" / (module + ".py")).read_text(encoding="utf-8"))
            classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
            self.assertTrue(set(names) <= classes)
        for selector in scope["not_run"]:
            module, name, *_ = selector.split(".")
            tree = ast.parse((ROOT / "tests" / (module + ".py")).read_text(encoding="utf-8"))
            self.assertIn(name, {node.name for node in tree.body if isinstance(node, ast.ClassDef)})

    def test_test_fixture_imports_have_no_dead_module_names(self):
        for path in (ROOT / "tests").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.module and node.module.startswith("test_"):
                    self.assertTrue((ROOT / "tests" / (node.module + ".py")).is_file(), (path.name, node.module))
                if node.module and node.module.startswith("tests.test_"):
                    self.assertTrue((ROOT / (node.module.replace(".", "/") + ".py")).is_file())
                if node.module == "tests":
                    for alias in node.names:
                        if alias.name.startswith("test_"):
                            self.assertTrue((ROOT / "tests" / (alias.name + ".py")).is_file())


if __name__ == "__main__":
    unittest.main()
