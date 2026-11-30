"""Non-gameplay tests for semantic experiment access and source preservation."""
import ast
from collections import Counter
import importlib
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ExperimentNavigationTests(unittest.TestCase):
    def test_namespace_import_is_lazy(self):
        code = (
            "import sys; sys.path.insert(0, " + repr(str(ROOT)) + "); "
            "import experiments.origin_diversity; "
            "assert not any(n == 'phase8' or n.startswith('experiments.origin_diversity.') "
            "or n == 'torch' or n == 'sts2_env' for n in sys.modules)"
        )
        subprocess.run([sys.executable, "-I", "-B", "-c", code], check=True)

    def test_every_migrated_module_imports_from_new_location(self):
        from experiments import origin_diversity as public
        for name, target in {'contracts': 'experiments.origin_diversity.contracts', 'training': 'experiments.origin_diversity.training', 'evaluation': 'experiments.origin_diversity.evaluation', 'development_reuse': 'experiments.origin_diversity.development_reuse', 'development_wave': 'experiments.origin_diversity.development_wave', 'event_admission': 'experiments.origin_diversity.event_admission', 'combat_admission': 'experiments.origin_diversity.combat_admission', 'recovery_state': 'experiments.origin_diversity.recovery_state', 'recovery': 'experiments.origin_diversity.recovery', 'replacement_wave': 'experiments.origin_diversity.replacement_wave'}.items():
            with self.subTest(name=name):
                module = importlib.import_module(target)
                original = importlib.import_module(target)
                self.assertIs(module, original)
                self.assertEqual(Path(module.__file__).resolve(),
                                 ROOT.joinpath(*target.split(".")).with_suffix(".py"))
                self.assertFalse((ROOT / "phase8").exists())

    def test_contract_outputs_and_symbol_identity(self):
        from experiments.origin_diversity import contracts
        from experiments.origin_diversity import contracts as original
        self.assertIs(contracts.exposure_indices, original.exposure_indices)
        for condition, distinct, repetitions in (("Sparse64", 64, 32),
                                                ("Sparse128", 128, 16)):
            indices = contracts.exposure_indices(condition)
            self.assertEqual(indices, original.exposure_indices(condition))
            self.assertEqual(len(indices), 2048)
            self.assertEqual(len(set(indices)), distinct)
            self.assertEqual(set(Counter(indices).values()), {repetitions})
        self.assertEqual(contracts.exposure_indices("Sparse64")[:4], (0, 64, 2, 66))
        self.assertEqual(contracts.exposure_indices("Sparse128")[:4], (0, 1, 2, 3))

    def test_unknown_names_and_legacy_locations_are_rejected(self):
        from experiments import origin_diversity as public
        with self.assertRaises(AttributeError):
            getattr(public, "not_an_experiment")
        self.assertFalse((ROOT / "release/phase9c_v1").exists())

    def test_package_discovery_includes_public_namespace(self):
        import tomllib
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertIn("experiments*", config["tool"]["setuptools"]["packages"]["find"]["include"])
        self.assertNotIn("phase8*", config["tool"]["setuptools"]["packages"]["find"]["include"])
        # The namespace contains no replacement optimization or experiment loop.
        tree = ast.parse((ROOT / "experiments/origin_diversity/__init__.py").read_text())
        self.assertEqual({n.name for n in tree.body if isinstance(n, ast.FunctionDef)},
                         set())


if __name__ == "__main__":
    unittest.main()
