"""Run reviewed non-gameplay migration fixtures; requires recorded Torch dependencies."""
import json
from pathlib import Path
import sys
import unittest
from contextlib import ExitStack
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
scope = json.loads((ROOT / "provenance/migration_test_scope.json").read_text(encoding="utf-8"))
print(json.dumps({"not_run_and_reasons": scope["not_run"]}), flush=True)
suite = unittest.TestSuite()
for module, classes in scope["selected_classes"].items():
    for cls in classes:
        class_id = module + "." + cls
        if class_id in scope["not_run"]:
            raise ValueError("Excluded test class was selected: " + class_id)
        for test in unittest.defaultTestLoader.loadTestsFromName(module + "." + cls):
            identity = module + "." + cls + "." + test._testMethodName
            excluded = any(identity == blocked or identity.startswith(blocked + ".")
                           for blocked in scope["not_run"])
            if excluded:
                continue
            suite.addTest(test)
selected_ids = [test.id() for test in suite]
for identity in selected_ids:
    if any(identity == blocked or identity.startswith(blocked + ".")
           for blocked in scope["not_run"]):
        raise ValueError("Prohibited/unavailable test entered suite: " + identity)
print(json.dumps({"selected_test_ids": selected_ids}), flush=True)
def prohibited(*args, **kwargs):
    raise AssertionError("Migration tests forbid checkpoint loading, native RNG, inference and optimizer steps")

with ExitStack() as guards:
    for target in ("torch.load", "torch.jit.load", "torch.nn.Module._call_impl",
                   "torch.optim.Adam.step", "sts2_env.core.rng.Rng.__init__"):
        guards.enter_context(patch(target, side_effect=prohibited))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
