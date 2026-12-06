"""Run the frozen hybrid on an explicitly supported, opened development origin."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import os


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sources():
    if not (ROOT / "frozen_source.json").is_file():
        return {"files": {}, "external_card_reference": {}}
    source = read("frozen_source.json")
    for name, entry in source["files"].items():
        if digest(ROOT / name) != entry["sha256"]:
            raise ValueError(f"Frozen source mismatch: {name}")
    return source


def bind_reference(directory, expected, allow_missing):
    from sts2_env.cards import reference_static_metadata as metadata

    actual = {p.name: digest(p) for p in directory.glob("*.cs")} if directory else {}
    if directory is not None and actual == expected:
        metadata.REFERENCE_CARD_DIR = directory.resolve()
        return "local reference matches candidate's retained research checkout"
    if allow_missing and not actual:
        if any((ROOT / metadata.REFERENCE_CARD_DIR).glob("*.cs")):
            raise ValueError("Unexpected default card reference files; supply --card-reference")
        return "reference-free seed-42 demonstration"
    missing = len(expected.keys() - actual.keys())
    extra = len(actual.keys() - expected.keys())
    changed = sum(actual[name] != expected[name] for name in actual.keys() & expected.keys())
    raise ValueError(f"Card reference mismatch (missing={missing}, extra={extra}, changed={changed}). "
                     "Set STS2_CARD_REFERENCE or pass --card-reference with the authorized directory.")


def _load_historical_combat(config, path):
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.save_util import load_from_zip_file
    from scripts.card_reliability import NoUpdateOptimizer
    from sts2_env.gym_env.card_selection_controller import verify_frozen_combat

    if digest(path) != config["combat_sha256"]:
        raise ValueError("Combat archive mismatch")
    data, _, _ = load_from_zip_file(path, device="cpu")
    policy_kwargs = dict(data["policy_kwargs"], optimizer_class=NoUpdateOptimizer)
    model = MaskablePPO.load(path, device="cpu", custom_objects={"policy_kwargs": policy_kwargs})
    verify_frozen_combat(model)
    model.policy.set_training_mode(False)
    return model


def _load_historical_card(root, config, path):
    import torch
    from sts2_env.gym_env.card_ppo_model import CardActorCritic, ModelConfig, policy_digest

    info = config["card"][root]
    if digest(path) != info["checkpoint_sha256"]:
        raise ValueError(f"Card root {root} archive mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["counters"]["update_count"] != info["update"]
            or state["provenance"]["manifest_sha256"] != config["training_manifest_sha256"]):
        raise ValueError(f"Card root {root} training provenance mismatch")
    with torch.random.fork_rng(devices=[]):
        model = CardActorCritic(ModelConfig(**config["card_model_config"]))
    model.load_state_dict(state["policy"], strict=True)
    if (model.architecture() != state["architecture"]
            or policy_digest(model) != info["tensor_sha256"]
            or state["policy_sha256"] != info["tensor_sha256"]):
        raise ValueError(f"Card root {root} tensor/schema mismatch")
    return model.eval().requires_grad_(False)


def choose_artifact(config, role, root=None, directory=None, model_format="auto"):
    """Select only by recorded hashes; never deserialize an unknown archive."""
    if model_format not in ("auto", "public", "historical"):
        raise ValueError("Unknown model format")
    historical = config["card"][root] if role == "card" else {
        "path": config["combat_path"], "checkpoint_sha256": config["combat_sha256"]}
    path = (Path(directory) / Path(historical["path"]).name) if directory is not None else ROOT / historical["path"]
    actual = digest(path)
    public = config.get("public_inference", {}).get(role, {})
    public = public.get(root, {}) if role == "card" else public
    if model_format != "historical" and public and actual == public["sha256"]:
        return path, public
    if model_format != "public" and actual == historical["checkpoint_sha256"]:
        return path, None
    raise ValueError("Checkpoint does not match the requested recorded public/historical identity")


def load_combat(config, directory=None, model_format="auto"):
    path, record = choose_artifact(config, "combat", directory=directory, model_format=model_format)
    if record is None:
        return _load_historical_combat(config, path)
    from sts2_env.gym_env.inference_checkpoint import load_combat as load_public
    return load_public(path, record, config)


def load_card(root, config, directory=None, model_format="auto"):
    path, record = choose_artifact(config, "card", root, directory, model_format)
    if record is None:
        return _load_historical_card(root, config, path)
    from sts2_env.gym_env.inference_checkpoint import load_card as load_public
    return load_public(path, record, config, root)


def run(model, combat, root, seed, action_seed, max_card_decisions):
    import torch
    from sts2_env.gym_env.card_policy_records import CardPolicyJournal, PolicyMetadata
    from sts2_env.gym_env.card_selection_controller import make_card_decision_env

    journal = CardPolicyJournal()
    env = make_card_decision_env(journal=journal, model=combat, allowed_seeds=(seed,),
                                 run_id_prefix="submission-development")
    generator = torch.Generator(device="cpu").manual_seed(action_seed)
    try:
        observation, info = env.reset(seed=seed)
        while not info["outcome"] and info["card_decisions"] < max_card_decisions:
            action, logp, value = model.sample(observation, env.action_masks(), generator)
            observation, _, _, _, info = env.step_with_policy(
                action, PolicyMetadata(f"submission:root{root}:u032", logp, value))
        actions = Counter(e["source"] for e in journal.events if e["kind"] == "frozen_step")
        picks = [dict(floor=e["floor"], action=e["selected_action"], command=e["semantic_command"])
                 for e in journal.events if e["kind"] == "decision"]
        return dict(root=root, external_seed=seed, action_seed=action_seed,
                    outcome=info["outcome"] or "demo_cutoff", floor=info["floor"], hp=info["hp"],
                    native_decisions=info["native_decisions"], card_decisions=picks, arm="D",
                    controller_sources=dict(actions))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", choices=("1", "2", "3"), default="1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action-seed", type=int, default=42)
    parser.add_argument("--max-card-decisions", type=int, choices=range(1, 201), default=200,
                        metavar="1..200")
    parser.add_argument("--development", action="store_true",
                        help="acknowledge a non-default origin is on the opened G1 development panel")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--card-reference", type=Path)
    reference.add_argument("--card-reference-cache", type=Path)
    reference.add_argument("--without-card-reference", action="store_true")
    parser.add_argument("--verify-models", action="store_true")
    parser.add_argument("--checkpoint-directory", type=Path,
                        help="Directory containing all four named artifacts; defaults to checkpoints/")
    parser.add_argument("--model-format", choices=("auto", "public", "historical"), default="auto",
                        help="Require public tensor-only or recorded historical archives; auto accepts either exact hash")
    args = parser.parse_args()
    if args.seed != 42 and not args.development:
        parser.error("Non-default origins require --development")

    if args.seed != 42 and args.seed not in read("development_origins.json")["opened_g1_development_origins"]:
        parser.error("Origin is outside the opened G1 development panel")
    source = verify_sources()
    config = read("models.json")
    import torch
    from sts2_env.gym_env.card_decision_env import check_seed
    from sts2_env.gym_env.card_selection_controller import controller_provenance

    if controller_provenance()["config_sha256"] != config["controller_config_sha256"]:
        raise ValueError("Arm D configuration mismatch")
    torch.set_num_threads(1)
    combat = load_combat(config, args.checkpoint_directory, args.model_format)
    if args.verify_models:
        for root in config["card"]:
            load_card(root, config, args.checkpoint_directory, args.model_format)
        print(json.dumps({"status": "verified", "combat": True, "card_roots": list(config["card"])}))
        return
    check_seed(args.seed, (args.seed,))
    if args.card_reference_cache:
        from card_reference_cache import install

        mode = install(args.card_reference_cache, source)
    else:
        directory = args.card_reference
        if directory is None and not args.without_card_reference and os.environ.get("STS2_CARD_REFERENCE"):
            directory = Path(os.environ["STS2_CARD_REFERENCE"])
        mode = bind_reference(directory, source["external_card_reference"], args.without_card_reference)
    result = run(load_card(args.root, config, args.checkpoint_directory, args.model_format), combat, args.root, args.seed, args.action_seed,
                 args.max_card_decisions)
    print(json.dumps({"reference_mode": mode, **result}, indent=2))


if __name__ == "__main__":
    main()
