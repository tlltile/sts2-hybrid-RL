"""Versioned tensor-only policy artifacts; no optimizer, RNG or recovery state."""
from __future__ import annotations

import hashlib
from pathlib import Path

COMBAT_FORMAT = "sts2-combat-inference-1"
CARD_FORMAT = "sts2-card-inference-1"
FIELDS = {"format", "role", "architecture", "interface", "policy", "policy_sha256", "provenance"}
COMBAT_INTERFACE = {"observations": 217, "actions": 115, "masked": True}
CARD_INTERFACE = {"observations": 2810, "actions": 17, "skip": 16,
                  "observation_schema": "public-card-selection-1"}
COMBAT_ARCHITECTURE = {
    "policy_class": "MaskableActorCriticPolicy", "net_arch": {"pi": [256, 256], "vf": [256, 256]},
    "activation": "Tanh", "features_extractor": "FlattenExtractor", "features_extractor_kwargs": {},
    "share_features_extractor": True, "normalize_images": True, "ortho_init": True, "squash_output": False,
    "observation_space": {"kind": "Box", "shape": [217], "dtype": "float32", "low": -1.0, "high": 10.0},
    "action_space": {"kind": "Discrete", "n": 115},
}


def archive_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_digest(state):
    """Includes every named parameter/buffer, dtype, shape and exact CPU bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def clone_policy(state):
    # Clone prevents serialized views from retaining unrelated backing storage.
    return {name: value.detach().cpu().contiguous().clone() for name, value in sorted(state.items())}


def expected_provenance(config, root=None):
    if root is None:
        return {"parent_archive_sha256": config["combat_sha256"],
                "training_archive_sha256": config["combat_original_sha256"]}
    info = config["card"][root]
    return {"parent_archive_sha256": info["checkpoint_sha256"],
            "training_archive_sha256": info["original_checkpoint_sha256"],
            "training_manifest_sha256": config["training_manifest_sha256"],
            "root": root, "update": info["update"]}


def read_payload(path, record, config, root=None):
    import torch

    path = Path(path)
    if path.stat().st_size != record["bytes"] or archive_digest(path) != record["sha256"]:
        raise ValueError("Public inference archive identity mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected_format = CARD_FORMAT if root is not None else COMBAT_FORMAT
    expected_role = "card-root-" + root if root is not None else "combat-v1"
    interface = CARD_INTERFACE if root is not None else COMBAT_INTERFACE
    if (not isinstance(state, dict) or set(state) != FIELDS or state["format"] != expected_format
            or record["format"] != expected_format or state["role"] != expected_role
            or state["interface"] != interface or state["provenance"] != expected_provenance(config, root)):
        raise ValueError("Public inference format/interface/provenance mismatch")
    if (not isinstance(state["policy"], dict) or not state["policy"]
            or any(not isinstance(k, str) or not isinstance(t, torch.Tensor) or not torch.isfinite(t).all()
                   for k, t in state["policy"].items())):
        raise ValueError("Expected only finite named policy tensors")
    if tensor_digest(state["policy"]) != record["tensor_sha256"] or state["policy_sha256"] != record["tensor_sha256"]:
        raise ValueError("Public inference tensor identity mismatch")
    return state


def load_exact_state(model, state):
    expected = model.state_dict()
    if set(state) != set(expected) or any(
            state[name].dtype != tensor.dtype or state[name].shape != tensor.shape for name, tensor in expected.items()):
        raise ValueError("Inference parameter/buffer name, dtype or shape mismatch")
    model.load_state_dict(state, strict=True)


class InferenceOptimizer:
    """Only satisfies SB3 policy construction; holds no optimizer state."""
    def __init__(self, *_args, **_kwargs):
        pass

    def step(self, *_args, **_kwargs):
        raise RuntimeError("Inference-only policy cannot optimize")

    def zero_grad(self, *_args, **_kwargs):
        raise RuntimeError("Inference-only policy cannot optimize")


class FrozenCombatPolicy:
    """The predict/space/policy interface used by the unchanged hybrid controller."""
    def __init__(self, policy):
        self.policy = policy
        self.observation_space = policy.observation_space
        self.action_space = policy.action_space

    def predict(self, observation, state=None, episode_start=None, deterministic=False, action_masks=None):
        return self.policy.predict(observation, state=state, episode_start=episode_start,
                                   deterministic=deterministic, action_masks=action_masks)


def load_combat(path, record, config):
    import gymnasium as gym
    import numpy as np
    import torch
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
    from stable_baselines3.common.torch_layers import FlattenExtractor
    from sts2_env.gym_env.card_selection_controller import verify_frozen_combat

    state = read_payload(path, record, config)
    if state["architecture"] != COMBAT_ARCHITECTURE:
        raise ValueError("Unsupported Combat inference architecture")
    with torch.random.fork_rng(devices=[]):
        policy = MaskableActorCriticPolicy(
            gym.spaces.Box(-1.0, 10.0, (217,), dtype=np.float32), gym.spaces.Discrete(115),
            lambda _: 0.0, net_arch=COMBAT_ARCHITECTURE["net_arch"], activation_fn=torch.nn.Tanh,
            ortho_init=True, features_extractor_class=FlattenExtractor, features_extractor_kwargs={},
            share_features_extractor=True, normalize_images=True, optimizer_class=InferenceOptimizer)
    load_exact_state(policy, state["policy"])
    policy.set_training_mode(False)
    policy.requires_grad_(False)
    model = FrozenCombatPolicy(policy)
    verify_frozen_combat(model)
    return model


def load_card(path, record, config, root):
    import torch
    from sts2_env.gym_env.card_ppo_model import CardActorCritic, ModelConfig, policy_digest

    state = read_payload(path, record, config, root)
    with torch.random.fork_rng(devices=[]):
        model = CardActorCritic(ModelConfig(**config["card_model_config"]))
    if state["architecture"] != model.architecture():
        raise ValueError("Card inference architecture/schema mismatch")
    load_exact_state(model, state["policy"])
    if policy_digest(model) != config["card"][root]["tensor_sha256"]:
        raise ValueError("Historical Card tensor identity mismatch")
    return model.eval().requires_grad_(False)


def make_combat_payload(model, config):
    import numpy as np

    policy = model.policy
    if (type(policy).__name__ != COMBAT_ARCHITECTURE["policy_class"]
            or policy.net_arch != COMBAT_ARCHITECTURE["net_arch"] or policy.activation_fn.__name__ != "Tanh"
            or type(policy.features_extractor).__name__ != "FlattenExtractor" or policy.features_extractor_kwargs != {}
            or not policy.share_features_extractor or not policy.normalize_images or not policy.ortho_init
            or policy.squash_output or policy.observation_space.shape != (217,)
            or policy.observation_space.dtype != np.dtype("float32") or model.action_space.n != 115
            or not np.all(policy.observation_space.low == -1) or not np.all(policy.observation_space.high == 10)):
        raise ValueError("Historical Combat architecture differs from the supported inference contract")
    tensors = clone_policy(policy.state_dict())
    return dict(format=COMBAT_FORMAT, role="combat-v1", architecture=COMBAT_ARCHITECTURE,
                interface=COMBAT_INTERFACE, policy=tensors, policy_sha256=tensor_digest(tensors),
                provenance=expected_provenance(config))


def make_card_payload(model, config, root):
    import torch
    from sts2_env.gym_env.card_ppo_model import CardActorCritic, ModelConfig

    with torch.random.fork_rng(devices=[]):
        architecture = CardActorCritic(ModelConfig(**config["card_model_config"])).architecture()
    tensors = clone_policy(model.state_dict())
    if tensor_digest(tensors) != config["card"][root]["tensor_sha256"]:
        raise ValueError("Historical Card policy changed before export")
    return dict(format=CARD_FORMAT, role="card-root-" + root, architecture=architecture,
                interface=CARD_INTERFACE, policy=tensors, policy_sha256=tensor_digest(tensors),
                provenance=expected_provenance(config, root))
