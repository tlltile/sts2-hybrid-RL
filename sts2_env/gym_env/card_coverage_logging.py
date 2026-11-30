"""Streamed public-only coverage evidence; no policy feature/reward changes.

Native methods are forwarded exactly once. Draw observations occur only after
delivery to the hand, never by inspecting remaining draw membership/order.
"""
from __future__ import annotations

from collections import Counter, deque
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from numbers import Integral
from pathlib import Path

from sts2_env.core.combat import CombatState
from sts2_env.gym_env.card_coverage_protocol import digest
from sts2_env.gym_env.card_selection_observation import canonical, card_public
from sts2_env.gym_env.card_selection_observation import CardSelectionUnsupported
from sts2_env.gym_env.episode_trace import MethodEvents, describe_action, snapshot
from sts2_env.gym_env.shop_event_actions import ShopEventActionAdapter
from sts2_env.core.gameplay_revisions import GAMEPLAY_REVISION, CARD_SUPPORT_CONTRACT, gameplay_revisions_match
from sts2_env.gym_env.boss_prefix import exception_diagnostic


def check_public_support(relics: list[str], *, gameplay_revision=None, support_contract=None) -> None:
    """Only a sealed matching revision/contract may admit the corrected relic."""
    # Plating may belong to an enemy, so admission is not conditional on the
    # player's relic inventory containing Pen Nib.
    if (gameplay_revision != GAMEPLAY_REVISION or support_contract != CARD_SUPPORT_CONTRACT
            or not gameplay_revisions_match()):
        raise CardSelectionUnsupported('Unverified Pen Nib/Plating/Dense Vegetation gameplay revision/support contract')


class CoverageJournal:
    """One bounded assignment per journal; no all-events/all-observations RAM list."""

    def __init__(self, directory: Path):
        self.stream = (directory/'events.jsonl').open('x', encoding='utf-8')
        self.observations = (directory/'observations.jsonl').open('x', encoding='utf-8')
        self.seen: set[str] = set()
        self.run_id = None
        self.endpoint = None
        self.counts = Counter()
        self._recent_rng_constructors = deque(maxlen=8)
        self.reward = 0.0
        self.choices = []  # <=2000 lightweight IDs/types, never dense observations.

    def append(self, kind: str, **record) -> None:
        for key in ('observation','next_observation'):
            if key in record:
                value = record.pop(key)
                identity = digest(value)
                if key == 'observation' and record.get('observation_sha256') != identity:
                    raise ValueError('Observation digest mismatch before persistence')
                if identity not in self.seen:
                    self.observations.write(canonical(dict(sha256=identity,value=value))+'\n')
                    self.observations.flush()
                    self.seen.add(identity)
                record[key+'_ref'] = identity
        if kind == 'run_start':
            if self.run_id is not None:
                raise ValueError('A coverage journal belongs to exactly one assignment')
            self.run_id = record['run_id']
        if kind == 'run_end' and self.endpoint is not None:
            raise ValueError('Duplicate terminal receipt')
        event = dict(schema='card-coverage-journal-2',kind=kind,
                     utc=datetime.now(timezone.utc).isoformat(),run_id=self.run_id,**{k:v for k,v in record.items() if k!='run_id'})
        self.stream.write(canonical(event)+'\n')
        self.stream.flush()
        self.counts[kind] += 1
        if kind in ('rng_constructor','rng_constructor_rejected'):
            self._recent_rng_constructors.append(dict(kind=kind,**record))
        if kind == 'run_end':
            self.endpoint = record
        elif kind == 'transition':
            self.reward += record['reward']
        elif kind == 'decision':
            card = record['card_identity']
            self.choices.append(dict(floor=record['floor'],selected_action=record['selected_action'],
                card=None if card is None else card['id'],type=None if card is None else card['type'],
                behavior_log_probability=record['log_probability'],legal_actions=sum(record['action_mask'])))

    def close(self) -> None:
        self.stream.close()
        self.observations.close()

    def rng_error_context(self):
        return [dict(row) for row in self._recent_rng_constructors]

    def accounting(self) -> dict:
        """Durably emitted event counts; never infer execution from a selection."""
        return dict(native_attempted=self.counts['native_attempt'], native_executed=self.counts['native_executed'],
                    native_wrapper_accepted=self.counts['native_accepted'], selected_card_actions=self.counts['decision'],
                    completed_card_macro_transitions=self.counts['transition'])


def public_context(env) -> dict:
    mgr=env.unwrapped._mgr
    if mgr is None:
        return dict(phase='uninitialized')
    rs=mgr.run_state; p=rs.player; combat=mgr.get_combat_state()
    return dict(phase=mgr.phase,act=rs.current_act_index,floor=rs.total_floor,
                room=getattr(mgr._current_room_type,'name',None),hp=combat.player.current_hp if combat else p.current_hp,
                run_hp=p.current_hp,max_hp=p.max_hp,gold=p.gold,deck_size=len(p.deck),
                relics=list(p.relics),upgraded_cards=sum(bool(c.upgraded) for c in p.deck),
                hand=[] if combat is None else [card_public(c) for c in combat.hand])


@contextmanager
def visible_draws(events: list):
    original=CombatState._apply_card_after_card_drawn_early
    def observed(combat,card,owner):
        if owner.is_player:
            events.append(card_public(card))  # Native code has already appended it to the hand.
        return original(combat,card,owner)
    CombatState._apply_card_after_card_drawn_early=observed
    try:
        yield
    finally:
        CombatState._apply_card_after_card_drawn_early=original


class PublicTraceAdapter(ShopEventActionAdapter):
    """Same semantic adapter with observational room/combat/card usage receipts."""

    def __init__(self, env, journal: CoverageJournal, *, gameplay_revision=None, support_contract=None):
        super().__init__(env)
        self.journal=journal
        self.gameplay_revision=gameplay_revision
        self.support_contract=support_contract
        self.module_owner='reset'
        self._observed_combat=None
        self._combat_index=0
        self._available=Counter()
        self._drawn=Counter()
        self._played=Counter()

    def _enter(self, combat):
        if combat is None or combat is self._observed_combat:
            return
        self._observed_combat=combat
        self._combat_index+=1
        self._available=Counter(c.card_id.name for c in combat.hand)
        self._drawn=Counter();self._played=Counter()
        mgr=self.unwrapped._mgr
        self.journal.append('combat_entry',combat_index=self._combat_index,
            public=public_context(self),enemy_ids=[e.monster_id for e in combat.enemies],
            visible_enemy_hp=[e.current_hp for e in combat.enemies],
            initial_hand=[card_public(c) for c in combat.hand],
            public_deck=[card_public(c) for c in mgr.run_state.player.deck],
            note='Encounter identity is observed enemy composition, not a hidden constructor/queue ID; opening hand denotes availability.')

    def reset(self, **kwargs):
        result=super().reset(**kwargs)
        self._observed_combat=None;self._combat_index=0
        self.journal.append('native_reset',public=public_context(self))
        self._enter(self.unwrapped._mgr.get_combat_state())
        return result

    def _observed_step(self, function, command):
        before=public_context(self);combat=self.unwrapped._mgr.get_combat_state()
        check_public_support(before['relics'], gameplay_revision=self.gameplay_revision, support_contract=self.support_contract)
        self._enter(combat)
        played_start=len(combat._card_play_finished_entries_combat) if combat else 0
        draws=[]
        # Capture only current public EVENT metadata before a failing handler can
        # clear it. Kept locally for one step; persisted only on error.
        mgr=self.unwrapped._mgr
        event_before=None
        if mgr.phase==mgr.PHASE_EVENT:
            event_before=dict(event_id=getattr(mgr._event_model,'event_id',None),
                options=[dict(option_id=o.option_id,label=o.label,description=o.description,enabled=o.enabled)
                    for o in mgr._event_options],
                legal_actions=mgr.get_available_actions())
        self.journal.append('native_attempt',module_owner=self.module_owner,command=command,public_before=before)
        with MethodEvents() as methods, visible_draws(draws):
            try:
                result=function()
            except BaseException as error:
                try:
                    after_error=public_context(self)
                except Exception as context_error:
                    after_error=dict(unavailable=f'{type(context_error).__name__}: {context_error}',last_available=before)
                self.journal.append('native_step_error',module_owner=self.module_owner,error=repr(error),
                    command=command,event_before=event_before,diagnostic=exception_diagnostic(error),
                    rng_constructor_context=getattr(self.journal,'rng_error_context',lambda:[])(),
                    public_before=before,public_after=after_error,observed_draws=draws,method_events=methods.events)
                raise
        # The native call returned successfully even if later observation/support
        # handling raises. Preserve that fact before reading any post-call state.
        self.journal.append('native_executed',module_owner=self.module_owner,command=command)
        after=public_context(self);new=self.unwrapped._mgr.get_combat_state()
        self._enter(new)
        observed=combat if combat is not None else new
        played=[]
        if observed is not None:
            start=played_start if observed is combat else 0
            played=[card_public(entry.card) for entry in observed._card_play_finished_entries_combat[start:]]
            self._drawn.update(c['id'] for c in draws)
            self._available.update(c['id'] for c in draws)
            self._available.update(c['id'] for c in before['hand']+after['hand'])
            self._played.update(c['id'] for c in played)
        self.journal.append('native_transition',module_owner=self.module_owner,command=command,
            public_before=before,public_after=after,observed_draws=draws,finished_card_plays=played,
            method_events=methods.events,reward=result[1],terminated=result[2],truncated=result[3],
            terminal_reason=result[4].get('termination_reason'))
        check_public_support(after['relics'], gameplay_revision=self.gameplay_revision, support_contract=self.support_contract)
        if combat is not None and combat.is_over:
            if any(getattr(r, '_attack_to_double', None) is not None for r in combat.relics
                   if r.relic_id.name == 'PEN_NIB'):
                raise CardSelectionUnsupported('Unsettled Pen Nib binding at combat termination')
        if combat is not None and (combat.is_over or result[2] or result[3] or new is not combat):
            self.journal.append('combat_exit',combat_index=self._combat_index,
                turn_counter=combat.turn_count,native_victory=bool(combat.is_over and combat.player_won),
                combat_hp_after_terminal_step=combat.player.current_hp,run_hp_after=after['run_hp'],
                observed_draw_counts=dict(self._drawn),observed_available_ids=sorted(self._available),
                finished_play_counts=dict(self._played),
                drawn_but_no_finished_play=sorted(set(self._drawn)-set(self._played)),
                available_but_no_finished_play=sorted(set(self._available)-set(self._played)),
                terminal_step_heal_events=[e for e in methods.events if e['type']=='heal'],
                note='Canonical-ID observational associations, not exact-copy counterfactuals; no observed draw is not proof of never drawn. HP is post terminal-step healing; retain raw heal scopes.')
            self._observed_combat=None
        return result

    def step(self, action):
        command=describe_action(self,int(action),snapshot(self))
        return self._observed_step(lambda:super(PublicTraceAdapter,self).step(action),command)

    def step_option(self, token):
        return self._observed_step(lambda:super(PublicTraceAdapter,self).step_option(token),json.loads(token.command_json))


class TraceController:
    def __init__(self, controller):
        self.controller=controller

    def choose(self,env,obs):
        decision=self.controller.choose(env,obs)
        env.module_owner='frozen:'+decision.source
        return decision

    def step(self,env,decision):
        # Legacy integer dispatch raises NativeEngineError *after* the inner
        # adapter has returned. Capture public inputs before that call; retain
        # them only if the outer dispatch fails. Never re-issue the action.
        try:
            before=public_context(env)
        except Exception as context_error:
            before=dict(unavailable=f'{type(context_error).__name__}: {context_error}')
        mgr=env.unwrapped._mgr
        command=None;map_before=None
        raw_action=getattr(decision,'action',None)
        action=int(raw_action) if isinstance(raw_action,Integral) else None
        if getattr(raw_action,'command_json',None) is not None:
            try:
                command=json.loads(raw_action.command_json)
            except (ValueError,TypeError):
                command=None
        try:
            if mgr.phase==getattr(mgr,'PHASE_MAP_CHOICE','MAP_CHOICE'):
                from sts2_env.gym_env.run_env import _LAYOUT
                actions=mgr.get_available_actions()
                route=getattr(mgr.run_state,'visited_map_coords',[])
                coord=route[-1] if route else None
                map_before=dict(current_coordinate=None if coord is None else [coord.col,coord.row],
                                legal_visible_destinations=actions)
                if action is not None and 0<=action-_LAYOUT.map_start<len(actions):
                    command=dict(actions[action-_LAYOUT.map_start])
            elif action is not None:
                command=dict(native_action=action)
        except Exception as error:
            map_before=dict(unavailable=f'{type(error).__name__}: {error}')
        errors_before=env.journal.counts['native_step_error']
        try:
            return self.controller.step(env,decision)
        except BaseException as error:
            # Semantic EVENT errors already have an inner durable record.
            if env.journal.counts['native_step_error']==errors_before:
                try:
                    after=public_context(env)
                except Exception as context_error:
                    after=dict(unavailable=f'{type(context_error).__name__}: {context_error}',last_available=before)
                env.journal.append('native_step_error',module_owner=env.module_owner,
                    dispatch_boundary='outer-controller',error=repr(error),
                    native_phase=before.get('phase'),native_action=action,
                    command=command,map_before=map_before,
                    selected_destination=None if command is None else command.get('coord'),
                    decision_source=getattr(decision,'source',None),
                    diagnostic=exception_diagnostic(error),public_before=before,public_after=after,
                    rng_constructor_context=getattr(env.journal,'rng_error_context',lambda:[])())
            raise
