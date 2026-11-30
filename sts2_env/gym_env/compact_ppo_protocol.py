"""Explicit compact PPO protocol, provenance and seed guards; no seed allocation."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import re
import sqlite3
from typing import Any, Iterator

from sts2_env.core.rng import Rng, deterministic_hash_code
from sts2_env.gym_env.compact_mvp_env import BUILD_VERSION, TASK_VERSION, ENCOUNTERS, HELDOUT_BUILDS, TRAIN_BUILDS, checked_seed
from sts2_env.gym_env.compact_mvp_observation import SCHEMA_HASH

RUNNER_VERSION = "compact-matched-ppo-v1"
SPLITS = ("train", "development", "validation", "final")
# Previously disclosed opened panels. This is deliberately not a novelty census.
OPENED = ((10000, 10099), (200000, 200019), (300000, 300019), (600000, 600009),
          (710000, 710009), (730000, 730019), (750000, 750000), (760000, 760019), (770000, 770039))
STREAMS = ("up_front", "shuffle", "unknown_map_point", "combat_card_generation", "combat_potion_generation",
           "combat_card_selection", "combat_energy_costs", "combat_targets", "monster_ai", "niche", "combat_orbs",
           "treasure_room_relics", "act_1_map", "act_2_map", "act_3_map")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path: str | Path, value: Any) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def append_event(path: str | Path, value: Any) -> None:
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def source_manifest() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    paths = [p for p in (root / "sts2_env").rglob("*") if p.suffix in (".py", ".json")]
    paths += [root / name for name in ("pyproject.toml", "uv.lock", "scripts/compact_ppo.py")]
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(paths)}


def runtime_manifest() -> dict:
    import torch
    return dict(python=platform.python_version(), platform=platform.platform(),
                packages={p: version(p) for p in ("numpy", "gymnasium", "torch", "stable-baselines3", "sb3-contrib")},
                cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch_threads=torch.get_num_threads(), deterministic=torch.are_deterministic_algorithms_enabled())


def protected(seed: int) -> bool:
    return 400000 <= seed <= 400099 or 770000 <= seed <= 770039


def opened(seed: int) -> bool:
    return any(low <= seed <= high for low, high in OPENED)


def named_seed(seed: int, name: str | None = None) -> int:
    return (seed + (deterministic_hash_code(name) if name else 0)) & 0xFFFFFFFF


def static_streams(origin: int) -> set[int]:
    """Known reset streams; runtime guard checks every actual constructor too."""
    base = named_seed(deterministic_hash_code(str(origin)))
    return {origin, named_seed(origin + 9999), base,
            *(named_seed(base, name) for name in STREAMS),
            *(named_seed(base + 1, name) for name in ("rewards", "shops", "transformations"))}


@dataclass(frozen=True)
class Case:
    origin: int
    build: str
    encounter: str

    @property
    def case_id(self) -> str:
        return digest(asdict(self))[:20]


def cases(config: dict, split: str) -> tuple[Case, ...]:
    spec = config["splits"][split]
    return tuple(Case(origin, build, encounter) for origin in spec["origins"]
                 for build in spec["builds"] for encounter in spec["encounters"])


def ordered_cases(items: tuple[Case, ...], schedule_seed: int) -> tuple[Case, ...]:
    return tuple(sorted(items, key=lambda case: digest([schedule_seed, asdict(case)])))


def checkpoint_steps(budget: int, rollout: int) -> list[int]:
    if budget <= 0 or budget % rollout:
        raise ValueError("Budget must be an exact number of complete rollouts")
    # Preserves the proposed 20/40/60/80/98-rollout checkpoints; scales to fallback.
    counts = [round((budget // rollout) * part / 98) * rollout for part in (20, 40, 60, 80)]
    return sorted(set([0, *[s for s in counts if 0 < s < budget], budget]))


def validate(config: dict, ledger: dict, *, engineering: bool = False) -> dict:
    if config["version"] != RUNNER_VERSION or config["schema_hash"] != SCHEMA_HASH:
        raise ValueError("Runner/schema revision mismatch")
    if config["task"] != task_contract():
        raise ValueError("Task/policy contract differs from reviewed implementation")
    hp = config["ppo"]
    if not all(type(hp[k]) is int and hp[k] > 0 for k in ("n_envs", "n_steps", "batch_size", "n_epochs")):
        raise ValueError("Positive integer PPO sizes required")
    rollout = hp["n_envs"] * hp["n_steps"]
    if hp["batch_size"] < 2 or rollout < 2 or rollout % hp["batch_size"]:
        raise ValueError("Complete batches and at least two rollout decisions required")
    expected_hp = set(template_hyperparameters())
    if set(hp) != expected_hp:
        raise ValueError("PPO options must be explicit and reviewed")
    for key in ("learning_rate", "gamma", "gae_lambda", "clip_range", "ent_coef", "vf_coef", "max_grad_norm"):
        if type(hp[key]) not in (float, int) or not math.isfinite(hp[key]) or hp[key] < 0:
            raise ValueError("Invalid numerical PPO option")
    if (not 0 < hp["learning_rate"] or not 0 < hp["clip_range"] < 1 or
            not 0 < hp["max_grad_norm"] or hp["gamma"] > 1 or hp["gae_lambda"] > 1 or
            hp["normalize_advantage"] is not True or hp["clip_range_vf"] is not None or hp["target_kl"] is not None):
        raise ValueError("Unsupported PPO conditioning or early-stop option")
    if (type(config["budget"]) is not int or config["device"] not in ("cpu", "cuda") or
            any(type(config[k]) is not int or config[k] <= 0 for k in ("max_decisions", "max_combat_turns"))):
        raise ValueError("Invalid budget, device or task limit")
    checkpoints = checkpoint_steps(config["budget"], rollout)
    if config["checkpoints"] != checkpoints:
        raise ValueError("Checkpoints must be sealed complete-rollout post-update positions")
    if config["source"] != source_manifest() or config["runtime"] != runtime_manifest():
        raise ValueError("Source/runtime differs from supplied protocol; reseal before execution")
    if not engineering:
        if config["budget"] not in (100352, 200704) or len(config["roots"]) != 3:
            raise ValueError("Main protocol requires one common approved budget and three paired roots")
        if not ledger.get("complete") or not ledger.get("artifacts") or not ledger.get("coverage_statement") or not ledger.get("rng_seeds"):
            raise ValueError("Reviewed historical seed inventory/coverage attestation is required")
        for record in ledger["artifacts"]:
            if file_hash(record["path"]) != record["sha256"]:
                raise ValueError("Historical inventory artifact changed")
    old_origins, old_rng = set(ledger.get("origin_seeds", [])), set(ledger.get("rng_seeds", []))
    for origin in old_origins:
        old_rng.update(static_streams(origin))
    owner, stream_owner = {}, {}
    all_builds = {r.name for r in TRAIN_BUILDS + HELDOUT_BUILDS}
    for split in SPLITS:
        spec = config["splits"][split]
        if engineering and split != "development":
            if spec["origins"]:
                raise ValueError("Engineering execution may use only the development fixture")
            continue
        if not spec["origins"] or not spec["builds"] or not spec["encounters"]:
            raise ValueError("Every split needs explicit origins/builds/encounters")
        if len(set(spec["origins"])) != len(spec["origins"]):
            raise ValueError("Duplicate origin allocation")
        if any(len(set(spec[k])) != len(spec[k]) for k in ("builds", "encounters")):
            raise ValueError("Duplicate case variants")
        if not set(spec["builds"]) <= all_builds or not set(spec["encounters"]) <= set(ENCOUNTERS):
            raise ValueError("Case exceeds compact population")
        if split == "train" and not set(spec["builds"]) <= {r.name for r in TRAIN_BUILDS}:
            raise ValueError("Held-out recipes cannot enter training")
        for origin in spec["origins"]:
            checked_seed(origin)
            if origin in owner:
                raise ValueError("All origin variants must stay in one split")
            owner[origin] = split
            for seed in static_streams(origin):
                if protected(seed) or (split != "development" and (opened(seed) or seed in old_rng)):
                    raise ValueError("Protected/opened/historical native stream")
                if seed in stream_owner and stream_owner[seed] != split:
                    raise ValueError("Cross-split derived stream collision")
                stream_owner[seed] = split
            if split != "development" and (origin in old_origins or opened(origin)):
                raise ValueError("Historical/opened origin is not novel")
    seeds, labels = set(), set()
    for root in config["roots"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", root["label"]):
            raise ValueError("Unsafe root label")
        if root["label"] in labels:
            raise ValueError("Duplicate learner root label")
        labels.add(root["label"])
        for seed in [root["schedule_seed"], *range(root["learner_seed"], root["learner_seed"] + hp["n_envs"])]:
            checked_seed(seed)
            if seed in seeds or (not engineering and seed in ledger.get("learner_seeds", [])):
                raise ValueError("Overlapping or historical learner/scheduler/worker stream")
            seeds.add(seed)
    checked_seed(config["random_seed"])
    if not engineering and (config["random_seed"] in seeds or config["random_seed"] in ledger.get("learner_seeds", [])):
        raise ValueError("Baseline RNG must be separate from learner/scheduler streams")
    if engineering and len(config["roots"]) != 1:
        raise ValueError("Exactly one engineering root required")
    if engineering and (config["splits"]["development"] != dict(origins=[42], builds=["starter"],
                       encounters=["setup_shrinker_beetle_weak"]) or config["budget"] > 2048):
        raise ValueError("Engineering scope is the existing seed42 starter/Shrinker fixture, at most2048 decisions")
    return dict(protocol_hash=digest(config), checkpoints=checkpoints,
                origin_splits=owner, static_rng_splits=stream_owner)


def reserve_static_streams(database: Path, config: dict) -> None:
    """Reserve declared streams before execution, including unopened final metadata."""
    with sqlite3.connect(database, timeout=30) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS rng (seed INTEGER PRIMARY KEY, split TEXT)")
        connection.execute("BEGIN IMMEDIATE")
        for split in SPLITS:
            for origin in config["splits"][split]["origins"]:
                for seed in static_streams(origin):
                    row = connection.execute("SELECT split FROM rng WHERE seed=?", (seed,)).fetchone()
                    if row and row[0] != split:
                        raise ValueError("Reserved cross-split RNG collision")
                    connection.execute("INSERT OR IGNORE INTO rng VALUES (?,?)", (seed, split))


def historical_rng_seeds(ledger: dict) -> frozenset[int]:
    """Build the immutable historical exclusion set once per isolated worker."""
    old = set(ledger.get("rng_seeds", []))
    for origin in ledger.get("origin_seeds", []):
        old.update(static_streams(origin))
    return frozenset(old)


@contextmanager
def rng_guard(database: Path, split: str, ledger: dict, event_path: Path,
              *, historical_seeds: frozenset[int] | None = None) -> Iterator[None]:
    """Worker-only observational interposition: check BEFORE every RNG init.

    It forwards original arguments unchanged, consumes no draws and changes no
    native implementation. SQLite serializes cross-worker/split registrations.
    """
    original = Rng.__init__
    old = historical_rng_seeds(ledger) if historical_seeds is None else historical_seeds
    def guarded(instance, seed=0, name=None, counter=0):
        effective = named_seed(seed, name)
        if protected(effective) or counter != 0 or (split != "development" and (opened(effective) or effective in old)):
            raise ValueError("Reserved/historical RNG constructor or counter restoration")
        with sqlite3.connect(database, timeout=30) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS rng (seed INTEGER PRIMARY KEY, split TEXT)")
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT split FROM rng WHERE seed=?", (effective,)).fetchone()
            if row and row[0] != split:
                raise ValueError("Runtime cross-split RNG collision")
            connection.execute("INSERT OR IGNORE INTO rng VALUES (?,?)", (effective, split))
        append_event(event_path, dict(kind="rng", seed=effective, name=name, split=split))
        original(instance, seed, name, counter)
    Rng.__init__ = guarded
    try:
        yield
    finally:
        Rng.__init__ = original


def template_hyperparameters() -> dict:
    return dict(n_envs=4, n_steps=512, batch_size=256, n_epochs=10, learning_rate=0.0003,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
                max_grad_norm=0.5, normalize_advantage=True, clip_range_vf=None, target_kl=None)


def task_contract() -> dict:
    return dict(task_version=TASK_VERSION, build_version=BUILD_VERSION, observation_shape=[482],
                tactical=425, build=57, actions=115, policy_hidden=dict(pi=[256, 256], vf=[256, 256]),
                activation="Tanh", optimizer="fresh Adam", build_initialization="zero first-layer columns",
                fidelity_repairs=["combat-deck-isolation-v1", "native-victory-healing-v1"])


def template() -> dict:
    """No allocated roots, origin IDs or implicit historical defaults."""
    return dict(version=RUNNER_VERSION, schema_hash=SCHEMA_HASH, task=task_contract(), source=source_manifest(), runtime=runtime_manifest(),
                budget=200704, checkpoints=[0,40960,81920,122880,163840,200704], roots=[], random_seed=None,
                device="cpu", max_decisions=2000, max_combat_turns=200,
                ppo=template_hyperparameters(),
                splits={s: dict(origins=[], builds=[r.name for r in TRAIN_BUILDS], encounters=list(ENCOUNTERS)) for s in SPLITS})
