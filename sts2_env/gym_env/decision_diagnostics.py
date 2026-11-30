"""Read-only serial diagnostics; never actor inputs or resumable snapshots."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.gym_env.action_space import (
    action_to_card_and_target, action_to_potion_and_target, is_potion_action,
)
from sts2_env.gym_env.episode_trace import card_record
from sts2_env.gym_env.observation import INTENT_TYPES, PLAYER_POWERS


def check_seed(seed):
    """Reject external AND derived native assessment seeds before reset."""
    native = int(np.random.default_rng(seed).integers(0, INT_MAX_EXCLUSIVE))
    if any(400000 <= s <= 400099 for s in (seed, native)):
        raise ValueError("Reserved assessment seed")
    return native


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def powers(owner):
    return {pid.name: dict(amount=p.amount, **(
        {"slow_cards_this_turn": p._slow_amount} if hasattr(p, "_slow_amount") else {}))
        for pid, p in owner.powers.items()}


def combat_snapshot(c):
    enemies = []
    for e in c.enemies:
        ai = c.enemy_ais.get(e.combat_id)
        enemies.append(dict(slot=len(enemies), id=e.monster_id, alive=e.is_alive,
                            hp=e.current_hp, max_hp=e.max_hp, block=e.block,
                            powers=powers(e), intents=[dict(type=i.intent_type.name,
                            damage=i.damage, hits=i.hits) for i in ai.current_move.intents]
                            if ai is not None and e.is_alive else []))
    choice = c.pending_choice
    return dict(turn=c.turn_count, hp=c.player.current_hp, max_hp=c.player.max_hp,
                block=c.player.block, energy=c.energy, player_powers=powers(c.player),
                hand=[card_record(card) for card in c.hand], enemies=enemies,
                discard=[card_record(card) for card in c.discard_pile],
                exhaust=[card_record(card) for card in c.exhaust_pile],
                draw_count=len(c.draw_pile),
                potions=[p.potion_id if p else None for p in c.potions],
                choice=None if choice is None else dict(prompt=choice.prompt,
                    selected=sorted(choice.selected_indices), minimum=choice.min_choices,
                    maximum=choice.max_choices, options=[card_record(o.card) for o in choice.options]))


def coverage(c):
    return dict(player_powers=sorted(p.name for p in c.player.powers if p not in PLAYER_POWERS),
                enemy_powers=sorted({p.name for e in c.enemies for p in e.powers
                    if p.name not in ("STRENGTH", "WEAK", "VULNERABLE")}),
                intents=sorted({i.intent_type.name for e in c.enemies if e.is_alive
                    for i in (c.enemy_ais[e.combat_id].current_move.intents
                              if e.combat_id in c.enemy_ais else []) if i.intent_type not in INTENT_TYPES}),
                hidden_alive=sum(e.is_alive for e in c.enemies[5:]),
                hand_overflow=max(0, len(c.hand)-10), potion_overflow=max(0, len(c.potions)-9),
                selection_candidates=len(c.pending_choice.options) if c.pending_choice else 0)


def describe(c, action):
    if c.pending_choice is not None:
        return dict(type="confirm" if action == 0 else "toggle", candidate=action-1)
    if is_potion_action(action):
        slot, target = action_to_potion_and_target(action)
        return dict(type="potion", slot=slot, target=target)
    hand, target = action_to_card_and_target(action)
    return dict(type="end_turn" if hand is None else "card", hand=hand, target=target,
                card=None if hand is None else card_record(c.hand[hand]))


def trace_combat(env, model, seed, scenario, stream, *, forced_prefix=()):
    """Optional legal action prefix enables exact one-action interventions.

    After the prefix, resume the SAME frozen deterministic policy. No copied
    combat state or RNG reconstruction is used.
    """
    check_seed(seed)
    obs, info = env.reset(seed=seed, options={"scenario_id": scenario})
    if obs.shape != (217,) or env.action_space.n != 115:
        raise ValueError("Expected unchanged combat v1 interface")
    rows = []
    while True:
        c = env.combat
        before, audit = combat_snapshot(c), coverage(c)
        mask = env.action_masks()
        action = (forced_prefix[len(rows)] if len(rows) < len(forced_prefix) else
                  int(model.predict(obs, action_masks=mask, deterministic=True)[0]))
        if not 0 <= action < len(mask) or not mask[action]:
            raise ValueError("Illegal frozen action")
        decision = describe(c, action)
        alternatives = [dict(action=int(a), **describe(c, int(a))) for a in np.flatnonzero(mask)]
        damage_start = len(c._damage_events_combat)
        obs_before = obs.tolist()
        obs, reward, done, truncated, info = env.step(action)
        after = combat_snapshot(c)  # Retain terminal combat; manager can hide it.
        row = dict(step=len(rows)+1, action=action, decision=decision, legal=alternatives,
                   observation=obs_before, before=before, after=after, coverage=audit,
                   damage=[dict(target="player" if target.is_player else target.monster_id,
                                unblocked=amount) for _, target, _, amount in
                           c._damage_events_combat[damage_start:]],
                   reward=reward, terminated=done, truncated=truncated)
        stream.write(json.dumps(row)+"\n")
        rows.append(row)
        if done or truncated:
            if len(rows) < len(forced_prefix):
                raise ValueError("Forced prefix extends beyond episode")
            break
    return dict(seed=seed, scenario=scenario, run_seed=info["run_seed"],
                reason=info["termination_reason"], win=info["is_success"],
                decisions=len(rows), final_enemies=after["enemies"],
                end_turn_with_legal_cards=sum(r["decision"]["type"] == "end_turn" and
                    any(a["type"] == "card" for a in r["legal"]) for r in rows),
                missing={key: sorted({v for r in rows for v in r["coverage"][key]})
                         for key in ("enemy_powers", "player_powers", "intents")},
                trace_sha256=digest(rows))


def stable_public(value):
    """Instance IDs use a process-global allocator; compare semantic state."""
    if isinstance(value, dict):
        return {k: stable_public(v) for k, v in value.items() if k != "instance_id"}
    if isinstance(value, list):
        return [stable_public(v) for v in value]
    return value


def historical_matches(current, historical):
    """Older trace schemas lack newer diagnostic fields; compare every old field."""
    if isinstance(historical, dict):
        return isinstance(current, dict) and all(
            key in current and historical_matches(current[key], value)
            for key, value in historical.items())
    if isinstance(historical, list):
        return isinstance(current, list) and len(current) == len(historical) and all(
            historical_matches(a, b) for a, b in zip(current, historical))
    return current == historical


def relic_diagnostic_state(player):
    # Diagnostic-only scalar runtime fields, including counters/flags. Not a
    # complete object serialization, and never sent to a policy.
    return [dict(type=type(r).__name__, scalar_state={k: v for k, v in vars(r).items()
            if v is None or isinstance(v, (str, int, float, bool))}) for r in player.relic_objects]


def replay_prefix(env_factory, seed, actions):
    """Keep the original live manager; replay every public action, never re-enter."""
    from sts2_env.gym_env.episode_trace import snapshot
    check_seed(seed)
    env = env_factory()
    try:
        obs, _ = env.reset(seed=seed)
        entries, transitions, observation_hashes = [], [], []
        previous_combat = None
        for index, action in enumerate(actions):
            mgr = env.unwrapped._mgr
            c = mgr.get_combat_state()
            mask = env.action_masks()
            state = stable_public(snapshot(env))
            if c is not None and c is not previous_combat and mgr._current_room_type.name in ("ELITE", "BOSS"):
                entries.append(dict(prefix_length=index, room=mgr._current_room_type.name,
                                    state=state, combat=combat_snapshot(c),
                                    relic_runtime_diagnostics=relic_diagnostic_state(mgr.run_state.player),
                                    observation=obs.tolist(), legal=np.flatnonzero(mask).tolist()))
            if not isinstance(action, int) or not 0 <= action < len(mask) or not mask[action]:
                raise ValueError(f"Illegal prefix action at {index}: {action}")
            previous_combat = c
            obs, reward, done, truncated, _ = env.step(action)
            observation_hashes.append(hashlib.sha256(obs.tobytes()).hexdigest())
            transitions.append(digest(dict(state=state, observation=obs.tolist(), action=action,
                                           legal=np.flatnonzero(mask).tolist(), reward=reward,
                                           done=done, truncated=truncated)))
            if done or truncated:
                if index != len(actions)-1:
                    raise ValueError("Prefix continues after terminal state")
                break
        return stable_public(dict(seed=seed, entries=entries, transitions=transitions,
                                  observation_hashes=observation_hashes,
                                  final=snapshot(env, terminal_combat=previous_combat)))
    finally:
        env.close()
