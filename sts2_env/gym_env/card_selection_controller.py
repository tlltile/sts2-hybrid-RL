"""Pinned historical V1 inference and fixed modular controllers for card readiness."""
from __future__ import annotations

import hashlib
from pathlib import Path

from sts2_env.gym_env.card_decision_env import CardDecisionEnv
from sts2_env.gym_env.card_policy_records import CardPolicyJournal
from sts2_env.gym_env.matched_strategy_evaluation_v2 import MatchedControllerV2
from sts2_env.gym_env.shop_event_actions import make_shop_event_env
from sts2_env.gym_env.state_aware_shop_event import CONFIG_PATH

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "output/hp_matched_v1_20261030/curriculum_seed1/final_model.zip"
CHECKPOINT_SHA256 = "3313fae60269dc4c05759eaa0469308a490c036f7826e8c683a1313485aa7081"
POLICY_SHA256 = "92f5a21bbfc2ee3e0ebe9cd29107136a2e3380bb6aba30afcbd0d9ff6a567506"


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def load_frozen_combat():
    """No compact substitution, optimizer update, fallback or checkpoint search."""
    import torch
    from sb3_contrib import MaskablePPO
    if file_hash(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("Pinned historical V1 checkpoint hash mismatch")
    torch.set_num_threads(1)
    model = MaskablePPO.load(CHECKPOINT, device="cpu")
    verify_frozen_combat(model)
    model.policy.set_training_mode(False)
    return model


def verify_frozen_combat(model) -> None:
    from sts2_env.gym_env.hp_curriculum import policy_digest
    if model.observation_space.shape != (217,) or model.action_space.n != 115 or policy_digest(model) != POLICY_SHA256:
        raise ValueError("Pinned V1 217/115 interface/tensor mismatch")


def controller_provenance() -> dict:
    modules = ("boss_prefix.py", "matched_strategy_evaluation.py", "matched_strategy_evaluation_v2.py",
               "state_aware_shop_event.py", "shop_event_actions.py", "run_env.py", "act1_env.py")
    return dict(combat_checkpoint=str(CHECKPOINT), checkpoint_sha256=CHECKPOINT_SHA256,
                policy_sha256=POLICY_SHA256, strategy_arm="D", config_sha256=file_hash(CONFIG_PATH),
                controller_sources={name:file_hash(Path(__file__).with_name(name)) for name in modules})


def make_card_decision_env(*, journal: CardPolicyJournal, model=None, **kwargs) -> CardDecisionEnv:
    """Act1 only. The caller explicitly supplies a journal and approved schedule."""
    if model is None:
        model = load_frozen_combat()
    verify_frozen_combat(model)
    # Dependencies are injected for future module replacement; this factory pins D.
    native = make_shop_event_env(character_id="Ironclad", ascension_level=0,
                                 max_steps=kwargs.get("max_native_decisions", 2000), max_combat_turns=200)
    return CardDecisionEnv(native, MatchedControllerV2(model, "D"), journal=journal, **kwargs)
