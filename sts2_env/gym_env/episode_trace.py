"""Project diagnostic instrumentation for frozen policies; never policy inputs.

Serial evaluation only: temporary method observers call the original methods
exactly once and return their original results. All patches are restored on exit.
Snapshots omit draw-pile order and future RNG. HP events are method-reported
amounts; direct assignments/max-HP changes may only appear in state deltas.
"""
from __future__ import annotations

from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import numpy as np

from sts2_env.core.combat import CombatState
from sts2_env.core.creature import Creature
from sts2_env.gym_env.action_space import (
    action_to_card_and_target, action_to_potion_and_target, is_potion_action,
)
from sts2_env.gym_env.run_env import _LAYOUT
from sts2_env.run.run_manager import RunManager
from sts2_env.run.run_state import PlayerState


def card_record(card):
    return dict(id=card.card_id.name, instance_id=card.instance_id,
                upgraded=card.upgraded, cost=card.cost,
                base_block=card.base_block or 0, base_damage=card.base_damage or 0,
                has_block_effect=bool(card.gains_block),
                type=card.card_type.name, enchantments=dict(card.enchantments))


def pending_choice(mgr):
    combat = mgr.get_combat_state()
    if combat is not None:
        return combat.pending_choice
    if mgr.run_state.pending_choice is not None:
        return mgr.run_state.pending_choice
    event = mgr._event_model
    return event.pending_choice if event is not None and mgr.phase == mgr.PHASE_EVENT else None


def snapshot(env, terminal_combat=None):
    mgr = env.unwrapped._mgr
    rs = mgr.run_state
    player = rs.player
    active_combat = mgr.get_combat_state()
    combat = active_combat or terminal_combat
    choice = pending_choice(mgr)
    owner = combat.player if combat else player
    potions = combat.potions if combat else player.potions
    return dict(
        phase=mgr.phase, act=rs.current_act_index, floor=rs.total_floor,
        room=getattr(mgr._current_room_type, "name", None), combat_active=active_combat is not None,
        hp=owner.current_hp, max_hp=owner.max_hp, run_hp=player.current_hp,
        gold=player.gold, relics=list(player.relics),
        potions=[p.potion_id if p else None for p in potions],
        deck=[card_record(c) for c in player.deck],
        route=[dict(col=c.col, row=c.row) for c in rs.visited_map_coords],
        choice=None if choice is None else dict(
            prompt=choice.prompt, selected=sorted(choice.selected_indices),
            minimum=choice.min_choices, maximum=choice.max_choices,
            can_confirm=choice.can_confirm(),
            options=[card_record(o.card) for o in choice.options]),
        combat=None if combat is None else dict(
            turn=combat.turn_count, hp=combat.player.current_hp,
            block=combat.player.block, energy=combat.energy,
            hand=[card_record(c) for c in combat.hand],
            enemies=[dict(id=e.monster_id, hp=e.current_hp, block=e.block,
                          intents=[dict(type=i.intent_type.name, damage=i.damage, hits=i.hits)
                                   for i in combat.enemy_ais[e.combat_id].current_move.intents]
                          if e.combat_id in combat.enemy_ais else []) for e in combat.enemies]),
        available_actions=mgr.get_available_actions(),
    )


def describe_action(env, action, before):
    """Describe V1 dispatch, rather than pretending manager-list index == action."""
    mgr = env.unwrapped._mgr
    actions = before["available_actions"]
    if before["choice"] is not None:
        return dict(type="confirm_choice" if action == 0 else "toggle_choice",
                    index=None if action == 0 else action - 1,
                    prompt=before["choice"]["prompt"])
    if before["combat"] is not None:
        if is_potion_action(action):
            slot, target = action_to_potion_and_target(action)
            return dict(type="use_potion", slot=slot, target=target,
                        potion=before["potions"][slot])
        hand, target = action_to_card_and_target(action)
        return dict(type="end_turn" if hand is None else "play_card", hand=hand,
                    target=target, card=None if hand is None else before["combat"]["hand"][hand])
    phase = before["phase"]
    if phase == mgr.PHASE_CARD_REWARD:
        if any(a["action"] == "pick_potion" for a in actions):
            kind = "pick_potion" if action == _LAYOUT.card_reward_start else "skip_potion"
        elif any(a["action"] == "pick_relic_reward" for a in actions):
            kind = "pick_relic_reward" if action == _LAYOUT.card_reward_start else "skip_relic"
        elif action == _LAYOUT.card_reward_reroll:
            kind = "reroll_card_reward"
        elif action == _LAYOUT.card_reward_start + 3:
            kind = "skip"
        else:
            index = (action - _LAYOUT.card_reward_start if action < _LAYOUT.card_reward_extra_start
                     else 3 + action - _LAYOUT.card_reward_extra_start)
            return next((dict(type="pick_card", **a) for a in actions
                         if a["action"] == "pick_card" and a["index"] == index),
                        dict(type="unmapped_card_reward", index=index))
        return next((dict(type=kind, **a) for a in actions if a["action"] == kind), dict(type=kind))
    if phase == mgr.PHASE_SHOP:
        candidates = [a for a in actions if a["action"] != "leave_shop"]
        local = action - _LAYOUT.shop_start
        chosen = dict(action="leave_shop") if local == 0 else candidates[local-1]
    elif phase == mgr.PHASE_MAP_CHOICE:
        chosen = actions[action - _LAYOUT.map_start]
    elif phase == mgr.PHASE_REST_SITE:
        chosen = [a for a in actions if a["action"] == "rest_option"][action-_LAYOUT.rest_start]
    elif phase == mgr.PHASE_EVENT:
        chosen = [a for a in actions if a["action"] == "event_choice"][action-_LAYOUT.event_start]
    elif phase == mgr.PHASE_BOSS_RELIC:
        chosen = actions[action-_LAYOUT.boss_relic_start]
    else:
        chosen = dict(action="collect")
    return dict(type=chosen["action"], **chosen)


def combat_diagnostics(before, after, legal_actions, decision):
    """Describe available choices and endpoint deltas, never grade decisions."""
    combat = before["combat"]
    if combat is None:
        return None
    alternatives = []
    if before["choice"] is None:
        for action in legal_actions:
            if action == 0 or is_potion_action(int(action)) or action >= _LAYOUT.player_select_start:
                continue
            hand, target = action_to_card_and_target(int(action))
            if hand is not None and hand < len(combat["hand"]):
                card = combat["hand"][hand]
                alternatives.append(dict(action=int(action), target=target, card=card,
                                         is_attack=card["type"] == "ATTACK",
                                         has_block_effect=card.get("has_block_effect",False),
                                         printed_block=card.get("base_block",0)))
    later = after["combat"]
    return dict(end_turn=decision["type"] == "end_turn", energy_before=combat["energy"],
                energy_remaining_on_end_turn=combat["energy"] if decision["type"] == "end_turn" else None,
                hp_before=combat["hp"], hp_after=later["hp"] if later else after["hp"],
                hp_delta=(later["hp"] if later else after["hp"])-combat["hp"],
                block_before=combat["block"], block_after=later["block"] if later else None,
                block_delta=later["block"]-combat["block"] if later else None,
                enemies_before=combat["enemies"], enemies_after=later["enemies"] if later else None,
                legal_card_alternatives=alternatives,
                note="Legal alternatives and printed values are descriptive, not counterfactual outcomes")


class MethodEvents:
    """Observe HP methods and actual potion attempts without replacing effects."""
    def __init__(self):
        self.events = []

    def __enter__(self):
        self.stack = ExitStack()
        for cls in (Creature, PlayerState):
            for method in ("lose_hp", "heal"):
                original = getattr(cls, method)
                def observer(original=original, method=method, cls=cls):
                    @wraps(original)
                    def wrapped(owner, amount, *args, **kwargs):
                        before = owner.current_hp
                        result = original(owner, amount, *args, **kwargs)
                        if cls is PlayerState or owner.is_player:
                            self.events.append(dict(type=method, scope=cls.__name__,
                                                    requested=amount, actual=result,
                                                    hp_before=before, hp_after=owner.current_hp))
                        return result
                    return wrapped
                self.stack.enter_context(patch.object(cls, method, observer()))
        original = CombatState.use_potion
        @wraps(original)
        def potion(combat, *args, **kwargs):
            slot_index = args[0] if args else kwargs["slot"]
            item = combat.potions[slot_index] if 0 <= slot_index < len(combat.potions) else None
            result = original(combat, *args, **kwargs)
            self.events.append(dict(type="potion_attempt", slot=slot_index,
                                    potion=item.potion_id if item else None, result=bool(result)))
            return result
        self.stack.enter_context(patch.object(CombatState, "use_potion", potion))
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)


def trace_episode(env, model, seed, stream, *, include_combat_diagnostics=False):
    """Write one JSONL decision per step; return evidence, not causal judgments."""
    import json
    import hashlib
    from collections import Counter

    obs, info = env.reset(seed=seed)
    from gymnasium.spaces import flatdim
    assert flatdim(env.observation_space) in (237,1179) and env.action_space.n == 157
    initial = snapshot(env)
    hp_lost = healed = potion_uses = 0
    rewards, combats, hp_events = [], [], []
    selection_counts = Counter()
    with MethodEvents() as observer:
        for step in range(1, env.unwrapped.max_steps + 1):
            before = snapshot(env)
            mask = env.action_masks()
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            action = int(action)
            if not 0 <= action < len(mask) or not mask[action]:
                raise ValueError(f"Masked action {action}")
            decision = describe_action(env, action, before)
            old_combat = env.unwrapped._mgr.get_combat_state()
            damage_index = len(old_combat._damage_events_combat) if old_combat else 0
            play_index = len(old_combat._card_play_finished_entries_combat) if old_combat else 0
            observer.events.clear()
            obs, reward, terminated, truncated, info = env.step(action)
            # Manager hides combat after death. Retain its final inventory and
            # HP for diagnostics, rather than substituting stale run inventory.
            after = snapshot(env, terminal_combat=old_combat if terminated or truncated else None)
            events = list(observer.events)
            hp_lost += sum(e["actual"] for e in events if e["type"] == "lose_hp")
            healed += sum(e["actual"] for e in events if e["type"] == "heal")
            potion_uses += sum(e["result"] for e in events if e["type"] == "potion_attempt")
            damage = []
            played = []
            if old_combat is not None:
                damage = [dict(dealer=getattr(dealer, "monster_id", None),
                               target=target.monster_id if not target.is_player else "player",
                               unblocked=amount)
                          for dealer, target, props, amount in old_combat._damage_events_combat[damage_index:]]
                played = [card_record(e.card) for e in old_combat._card_play_finished_entries_combat[play_index:]]
            if after["combat"] is not None and old_combat is None:
                combats.append(dict(floor=after["floor"], room=after["room"], hp_entry=after["hp"],
                                    enemies=[e["id"] for e in after["combat"]["enemies"]]))
            if decision["type"] in ("pick_card", "skip", "pick_potion", "skip_potion"):
                rewards.append(dict(step=step, floor=before["floor"], decision=decision))
            if before["choice"] is not None:
                selection_counts[f"{before['floor']}:{before['choice']['prompt']}:{action}"] += 1
            if any(e["type"] in ("lose_hp", "heal") and e["actual"] for e in events):
                hp_events.append(dict(step=step, floor=before["floor"], decision=decision,
                                      events=[e for e in events if e["type"] in ("lose_hp", "heal")], damage=damage))
            extra = dict(combat_diagnostics=combat_diagnostics(before,after,np.flatnonzero(mask),decision)) if include_combat_diagnostics else {}
            if isinstance(obs,dict):
                # Diagnostic serialization only; the original Dict went to predict.
                digest=hashlib.sha256()
                for key,value in sorted(obs.items()):
                    digest.update(key.encode("utf-8"));digest.update(value.tobytes())
                obs_hash=digest.hexdigest()
                if after["choice"] is not None:
                    extra["selection_observation_after"]={key:obs[key].tolist() for key in
                        ("selection_header","selection_candidates","capacity_status")}
            else:
                obs_hash=hashlib.sha256(obs.tobytes()).hexdigest()
            stream.write(json.dumps(dict(seed=seed, step=step, action=action, decision=decision,
                                         observation_sha256=obs_hash,
                                         legal_actions=np.flatnonzero(mask).tolist(), before=before, after=after,
                                         method_events=events, damage_events=damage, executed_cards=played,
                                         reward=reward, terminated=terminated, truncated=truncated,
                                         info={k:v for k,v in info.items() if k != "action_mask"}, **extra)) + "\n")
            if terminated or truncated:
                break
    return dict(seed=seed, internal_run_seed=env.unwrapped._mgr.run_state.seed,
                steps=step, floor=info["floor"], success=info["is_success"],
                reason=info["termination_reason"], terminated=terminated, truncated=truncated,
                boss_reached=info["boss_reached"], boss_defeated=info["boss_defeated"],
                initial=initial, final=after, hp_lost_method_total=hp_lost,
                healed_method_total=healed, potion_uses=potion_uses,
                combats=combats, reward_decisions=rewards, hp_events=hp_events,
                selection_action_counts=dict(selection_counts), final_decision=decision)
