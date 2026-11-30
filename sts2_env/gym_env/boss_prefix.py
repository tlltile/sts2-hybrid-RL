"""Native Act 1 collection via public Gym actions. No save-state reconstruction."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import logging
import traceback

import numpy as np

from sts2_env.core.enums import RoomType
from sts2_env.core.rng import Rng
from sts2_env.gym_env.act1_env import Act1Env
from sts2_env.gym_env.decision_diagnostics import (
    check_seed, combat_snapshot, digest, relic_diagnostic_state, stable_public,
)
from sts2_env.gym_env.episode_trace import snapshot, pending_choice
from sts2_env.gym_env.observation_v2 import capacity_status
from sts2_env.gym_env.run_env import STS2RunEnv, _LAYOUT

COLLECTOR_VERSION = "native-boss-prefix-1"
STRATEGY_VERSION = "visible-survival-1"
LIMITS = dict(max_steps=2000, max_combat_turns=200)


def make_env():
    # No implicit reset before the assessment-seed guard.
    return Act1Env(STS2RunEnv(character_id="Ironclad", ascension_level=0, **LIMITS))


def boss_entry(env):
    mgr = env.unwrapped._mgr
    c = mgr.get_combat_state()
    return (mgr.run_state.current_act_index == 0 and mgr._current_room_type == RoomType.BOSS
            and c is not None and not c.is_over and c.player.is_alive)


def rng_receipt(env):
    """Private integrity hashes only; never collector or policy observations.

    Hash actual native generator state rather than assuming seed/counter alone
    covers Gaussian sampling. These hashes cannot restore a generator.
    """
    mgr = env.unwrapped._mgr
    streams = {k: v for k, v in vars(mgr.run_state.rng).items() if isinstance(v, Rng)}
    streams.update({f"map_{k}": v for k, v in mgr.run_state.rng.map_rngs.items()})
    c = mgr.get_combat_state()
    if c is not None:
        streams["combat_local"] = c.rng
    return {name: digest(vars(rng._rng)) for name, rng in sorted(streams.items())}


NATIVE_ERROR_DIAGNOSTICS = "native-error-diagnostics-2"


class NativeEngineError(RuntimeError):
    """An engine log failure, retaining serializable original exception evidence."""
    def __init__(self, errors):
        self.native_errors = errors
        super().__init__("Native engine error during collection: " + "; ".join(e['log_message'] for e in errors))


def exception_diagnostic(error):
    """Failure-only metadata, never a policy observation or live traceback object."""
    return dict(schema=NATIVE_ERROR_DIAGNOSTICS,exception_type=type(error).__name__,
        exception_message=str(error),traceback=''.join(traceback.format_exception(type(error),error,error.__traceback__)),
        native_errors=getattr(error,'native_errors',[]))


def native_step(env, action):
    """Surface engine errors that the legacy run env otherwise converts to loss."""
    errors = []
    class Capture(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.ERROR:
                info=record.exc_info
                row=dict(log_message=record.getMessage(),logger=record.name,
                    exception_type=info[0].__name__ if info and info[0] else None,
                    exception_message=str(info[1]) if info and info[1] is not None else None,
                    traceback=''.join(traceback.format_exception(*info)) if info and info[0] else None)
                if record.msg=="STS2RunEnv.step failed during phase %s with action %s" and len(record.args)==2:
                    row.update(transport_phase=record.args[0],transport_action=record.args[1])
                errors.append(row)
    logger = logging.getLogger("sts2_env.gym_env.run_env")
    handler = Capture()
    logger.addHandler(handler)
    try:
        result = env.step(action)
    except BaseException as error:
        # A damaged engine may log its original failure, then raise again while
        # encoding the terminal state. Keep both failures instead of losing the
        # already captured underlying exception when step() does not return.
        if errors:
            raise NativeEngineError(errors) from error
        raise
    finally:
        logger.removeHandler(handler)
    if errors:
        raise NativeEngineError(errors)
    return result


def state_record(env):
    mgr = env.unwrapped._mgr
    rs = mgr.run_state
    c = mgr.get_combat_state()
    return stable_public(dict(public=snapshot(env),
        combat=combat_snapshot(c) if c else None,
        relic_runtime=relic_diagnostic_state(rs.player),
        history=[dict(point=e.map_point_type.name, room=e.room_type.name) for e in rs.map_point_history],
        native_seed=rs.seed, act_floor=rs.act_floor, potion_capacity=rs.player.max_potion_slots,
        action_capacity_flags=capacity_status(mgr, pending_choice(mgr)).tolist(),
        rng_integrity=rng_receipt(env)))


def route_costs(moves, act_map):
    """Look only at visible node symbols/edges, never resolved UNKNOWN rooms."""
    weights = dict(ELITE=12., MONSTER=4., UNKNOWN=3., REST_SITE=-3.,
                   SHOP=0., TREASURE=-1., BOSS=0., ANCIENT=0.)

    @lru_cache(None)
    def cost(point):
        children = [p for p in point.children if p.row > point.row]
        return weights.get(point.point_type.name, 2.) + (min(map(cost, children)) if children else 0.)

    from sts2_env.map.map_point import MapCoord
    return [cost(act_map.get_point(MapCoord(*a["coord"]))) for a in moves]


def card_priority(card_id):
    # Small documented acquisition/upgrade priority list; no generated outcomes.
    preferred = ("SHRUG_IT_OFF", "POMMEL_STRIKE", "TWIN_STRIKE", "UPPERCUT", "INFLAME",
                 "BATTLE_TRANCE", "CLEAVE", "IRON_WAVE", "BASH")
    return preferred.index(card_id) if card_id in preferred else len(preferred)


class NativeCollector:
    """Frozen combat policy plus a separately named visible strategy controller."""
    def __init__(self, combat_model, strategy="survival"):
        if strategy not in ("survival", "first"):
            raise ValueError("Unknown collection strategy")
        self.model, self.strategy = combat_model, strategy

    def choose(self, env, obs):
        mgr = env.unwrapped._mgr
        mask = env.action_masks()
        choice = pending_choice(mgr)
        if choice is not None and choice.num_options > 114:
            raise RuntimeError("Unrepresentable native selection capacity")
        c = mgr.get_combat_state()
        if c is not None and (any(e.is_alive for e in c.enemies[5:]) or len(c.hand) > 10 or len(c.potions) > 9):
            raise RuntimeError("Unrepresentable native combat capacity")
        if choice is not None:
            # Explicit coordinator, rather than repeatedly toggling selected cards.
            if choice.can_confirm() and mask[0]:
                return 0, "choice-confirm"
            options = [(i, o) for i, o in enumerate(choice.options) if mask[i+1]
                       and i not in choice.selected_indices and (not choice.is_multi or choice.can_toggle(i))]
            if not options:
                raise RuntimeError("No legal selection progress")
            if choice.purpose == "upgrade":
                key = lambda pair: (card_priority(pair[1].card.card_id.name), pair[0])
            elif choice.purpose in ("remove", "discard", "exhaust"):
                key = lambda pair: (pair[1].card.card_type.name not in ("STATUS", "CURSE"),
                                    pair[1].card.card_id.name != "STRIKE_IRONCLAD", pair[0])
            else:
                key = lambda pair: (pair[0],)
            return min(options, key=key)[0]+1, "choice-progress"
        if c is not None:
            action = int(self.model.predict(obs[:217], action_masks=mask[:115], deterministic=True)[0])
            return action, "frozen-combat-v1"
        actions = mgr.get_available_actions()
        phase = mgr.phase
        if phase == mgr.PHASE_MAP_CHOICE:
            costs = route_costs(actions, mgr.run_state.map) if self.strategy == "survival" else [0]*len(actions)
            index = min(range(min(len(actions), 5)), key=lambda i: (costs[i], i))
            return _LAYOUT.map_start+index, "visible-route"
        if phase == mgr.PHASE_REST_SITE:
            rest = [a for a in actions if a["action"] == "rest_option"]
            player = mgr.run_state.player
            desired = "HEAL" if player.current_hp < .8*player.max_hp else "SMITH"
            index = next((i for i,a in enumerate(rest) if a["option_id"] == desired), 0)
            return _LAYOUT.rest_start+index, "native-rest"
        if phase == mgr.PHASE_CARD_REWARD:
            if any(a["action"] in ("pick_potion", "pick_relic_reward") for a in actions):
                return _LAYOUT.card_reward_start, "native-inventory-reward"
            cards = [a for a in actions if a["action"] == "pick_card"]
            if cards and (len(mgr.run_state.player.deck) < 18 or not any(a["action"] == "skip" for a in actions)):
                chosen = min(cards, key=lambda a: (card_priority(a["card_id"]), a["index"]))
                i = chosen["index"]
                return (_LAYOUT.card_reward_start+i if i < 3 else _LAYOUT.card_reward_extra_start+i-3), "native-card-reward"
            return _LAYOUT.card_reward_start+3, "native-reward-skip"
        if phase == mgr.PHASE_SHOP:
            # Leave rather than claim an unvalidated purchase optimizer.
            return _LAYOUT.shop_start, "native-shop-leave"
        if phase == mgr.PHASE_EVENT:
            return _LAYOUT.event_start, "native-event-first"
        if phase == mgr.PHASE_TREASURE:
            return _LAYOUT.treasure_start, "native-treasure"
        raise RuntimeError(f"Unsupported native phase: {phase}")


def collect(seed, controller, *, probe_steps=12):
    """Stop at first player decision of the genuine Boss; probe on same manager."""
    check_seed(seed)
    env = make_env()
    actions, trajectory, records = [], [], []
    counts = Counter()
    entry = None
    done = truncated = False
    try:
        obs, _ = env.reset(seed=seed)
        for _ in range(LIMITS["max_steps"]):
            if boss_entry(env):
                entry = dict(prefix_length=len(actions), state=state_record(env),
                             observation=obs.tolist(), legal=np.flatnonzero(env.action_masks()).tolist())
                break
            before = state_record(env)
            action, source = controller.choose(env, obs)
            if not 0 <= action < env.action_space.n or not env.action_masks()[action]:
                raise RuntimeError(f"Collector illegal action: {action}")
            records.append(dict(step=len(actions), source=source, before=before, action=action))
            counts[source] += 1
            actions.append(action)
            obs, reward, done, truncated, info = native_step(env, action)
            trajectory.append(digest(dict(state=state_record(env), observation=obs.tolist(),
                                          legal=np.flatnonzero(env.action_masks()).tolist(),
                                          reward=reward, done=done, truncated=truncated)))
            if done or truncated:
                break
        prefix = list(actions)
        probe = []
        if entry is not None:
            for _ in range(probe_steps):
                action, source = controller.choose(env, obs)
                if not env.action_masks()[action]:
                    raise RuntimeError("Illegal probe action")
                probe.append(action)
                obs, reward, done, truncated, info = native_step(env, action)
                trajectory.append(digest(dict(state=state_record(env), observation=obs.tolist(),
                                              legal=np.flatnonzero(env.action_masks()).tolist(),
                                              reward=reward, done=done, truncated=truncated)))
                if done or truncated:
                    break
        return dict(schema=COLLECTOR_VERSION, seed=seed, native_seed=env.unwrapped._mgr.run_state.seed,
                    actions=prefix, probe_actions=probe, entry=entry, transitions=trajectory,
                    decisions=records, action_sources=dict(counts), final=state_record(env),
                    reason="boss_entry" if entry else info.get("termination_reason", "limit"))
    finally:
        env.close()


def replay(record):
    """Replay recipe without collector/model; validate entry and every transition."""
    check_seed(record["seed"])
    env = make_env()
    try:
        obs, _ = env.reset(seed=record["seed"])
        transitions = []
        for index, action in enumerate(record["actions"]+record["probe_actions"]):
            if record["entry"] is not None and index == len(record["actions"]):
                verify_entry(env, obs, record["entry"])
            if not 0 <= action < env.action_space.n or not env.action_masks()[action]:
                raise ValueError(f"Replay illegal action at {index}")
            obs, reward, done, truncated, _ = native_step(env, action)
            transitions.append(digest(dict(state=state_record(env), observation=obs.tolist(),
                                          legal=np.flatnonzero(env.action_masks()).tolist(),
                                          reward=reward, done=done, truncated=truncated)))
            if (done or truncated) and index != len(record["transitions"])-1:
                raise ValueError("Replay ended before recipe")
        if record["entry"] is not None and not record["probe_actions"]:
            verify_entry(env, obs, record["entry"])
        if transitions != record["transitions"] or state_record(env) != record["final"]:
            raise ValueError("Native replay integrity drift")
        return True
    finally:
        env.close()


def verify_entry(env, obs, entry):
    if (not boss_entry(env) or state_record(env) != entry["state"] or
            obs.tolist() != entry["observation"] or np.flatnonzero(env.action_masks()).tolist() != entry["legal"]):
        raise ValueError("Boss entry integrity drift")


def open_boss_prefix(record):
    """Return the SAME live manager reached by a verified native action prefix.

    Caller owns env.close(). This does not reset combat counters, re-enter a
    room, restore a partial JSON state, or attach any training policy.
    """
    if record.get("schema") != COLLECTOR_VERSION or record.get("entry") is None:
        raise ValueError("Require a versioned genuine Boss-entry recipe")
    check_seed(record["seed"])
    env = make_env()
    try:
        obs, info = env.reset(seed=record["seed"])
        transitions = []
        for action in record["actions"]:
            if not isinstance(action, int) or not 0 <= action < env.action_space.n or not env.action_masks()[action]:
                raise ValueError("Illegal Boss prefix action")
            obs, reward, done, truncated, info = native_step(env, action)
            transitions.append(digest(dict(state=state_record(env), observation=obs.tolist(),
                                          legal=np.flatnonzero(env.action_masks()).tolist(),
                                          reward=reward, done=done, truncated=truncated)))
            if done or truncated:
                raise ValueError("Boss prefix ended before live entry")
        if transitions != record["transitions"][:len(record["actions"])]:
            raise ValueError("Boss prefix transition drift")
        verify_entry(env, obs, record["entry"])
        return env, obs, info
    except BaseException:
        env.close()
        raise
