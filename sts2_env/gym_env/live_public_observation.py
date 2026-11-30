"""Live native public sampling without a renderer, AI reads or action interception.

The existing legacy observation is an already-published public input channel.
Where that channel cannot establish a complete field, this source fails closed.
Snapshot history is never promoted to a complete card-play/relic event stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sts2_env.cards.base import CardInstance
from sts2_env.core.enums import PowerId, RoomType
from sts2_env.powers.base import PowerInstance
from . import observation as legacy_layout
from .native_public_state import (
    CardBaseline, CostDisplay, EnemyDisplay, IntentDisplay, Issue, NativePublicDisplay,
    NativePublicStateProvider, PowerDisplay, ProjectionResult, PublicHistory,
    PublicRunContext, PublicStateError, fail, reviewed_effective_costs,
)
from .structured_combat_observation import EncodingResult, StructuredCombatEncoder


@dataclass(frozen=True)
class SeenChoice:
    """Observed chooser state, not an inferred play/start/completion event."""

    choice: object = field(repr=False)
    options: tuple[object, ...] = field(repr=False)
    cards: tuple[object, ...] = field(repr=False)
    selected: tuple[int, ...]
    purpose: str


@dataclass(frozen=True)
class SeenDecision:
    sequence: int
    run_state: object | None = field(repr=False)
    player_state: object | None = field(repr=False)
    combat: object | None = field(repr=False)
    turn: int | None
    choice: SeenChoice | None
    status: str
    issues: tuple[Issue, ...]


@dataclass(frozen=True)
class LiveObservation:
    """One fresh sampling attempt, including partial-source diagnostics."""

    sequence: int
    result: EncodingResult
    display: NativePublicDisplay | None = field(default=None, repr=False)
    history: PublicHistory | None = field(default=None, repr=False)
    published_intents: tuple[tuple[IntentDisplay | None, ...], ...] = ()


@dataclass
class OwnerHistory:
    """Owner/run-bound snapshots; never a declaration of complete event history."""

    run_state: object = field(repr=False)
    player_state: object = field(repr=False)
    baselines: tuple[CardBaseline, ...] = field(default=(), repr=False)
    identities: tuple[tuple[object, str], ...] = field(default=(), repr=False)
    baseline_combat: object | None = field(default=None, repr=False)
    pending_baseline: bool = False


class PublicSnapshotLedger:
    """Retain observations and pre-combat faces without reading native histories."""

    def __init__(self, *, capacity: int = 4096):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Positive public snapshot capacity required")
        self.capacity = capacity
        self.records: list[SeenDecision] = []
        self.owners: list[OwnerHistory] = []

    def owner(self, run_state: Any, player_state: Any) -> OwnerHistory:
        for owner in self.owners:
            if owner.run_state is run_state and owner.player_state is player_state:
                return owner
        owner = OwnerHistory(run_state, player_state)
        self.owners.append(owner)
        return owner

    def capture_noncombat(self, run_state: Any, player_state: Any) -> None:
        """Snapshot inspectable persistent card faces outside native combat."""
        baselines = []
        for card in player_state.deck:
            if not isinstance(card, CardInstance):
                continue
            values = (card.base_damage or 0, card.base_block or 0, card.cost, card.star_cost)
            if type(card.upgraded) not in (bool, int) or card.upgraded not in (0, 1):
                continue
            if any(type(value) is not int or value < 0 for value in values):
                continue
            baselines.append(CardBaseline(card, *values, int(card.upgraded)))
        owner = self.owner(run_state, player_state)
        owner.baselines = tuple(baselines)
        owner.identities = tuple((baseline.card, baseline.card.card_id.name) for baseline in baselines)
        owner.baseline_combat, owner.pending_baseline = None, True

    def for_combat(self, run_state: Any, state: Any, combat: Any) -> PublicHistory:
        owner = self.owner(run_state, state.player_state)
        if owner.pending_baseline:
            owner.baseline_combat, owner.pending_baseline = combat, False
        elif owner.baseline_combat is not combat:
            # A missed noncombat boundary is not permission to call last fight's
            # opening face the next fight's permanent baseline.
            owner.baselines, owner.identities = (), ()
            owner.baseline_combat = combat
        visible = (*state.hand, *state.discard, *state.exhaust, *state.play)
        admitted = []
        for baseline, (original, identity) in zip(owner.baselines, owner.identities):
            current = next((card for card in visible if card is original), None)
            if current is not None and current.card_id.name == identity:
                admitted.append(baseline)
        # A decision snapshot is not proof of every activation, application,
        # acquisition or turn boundary. Never infer counters from native arrays.
        return PublicHistory(state.player_state, combat, combat.turn_count, (), False, (), tuple(admitted))


class LivePublicCombatSource:
    """Opt-in observer of an existing manager; no reset/step/action dispatch.

    Supply the current upstream native 217-prefix and 115-mask on every combat
    call. This source neither regenerates those inputs nor accepts hand-built
    NativePublicDisplay/PublicEvent objects as proof of live public information.
    """

    def __init__(self, manager: Any, *, enabled: bool = False, history_capacity: int = 4096):
        self.manager = manager
        self.enabled = enabled
        self.provider = NativePublicStateProvider(enabled=True)
        self.encoder = StructuredCombatEncoder(contract=self.provider.contract)
        self.ledger = PublicSnapshotLedger(capacity=history_capacity)
        self.attempts = 0
        self._outcomes: list[tuple[str, tuple[Issue, ...]]] = []

    def _failed(self, issue: Issue) -> EncodingResult:
        return self.encoder.encode(ProjectionResult(issue.status, None, (issue,)))

    @staticmethod
    def _inverse(value: np.float32, divisor: int) -> int | None:
        """Recover only an unambiguously encoded nonnegative integer, not clips."""
        if not np.isfinite(value) or value < 0 or value >= 10:
            return None
        number = round(float(value) * divisor)
        return number if np.float32(number / divisor) == value else None

    def _partial_intents(self, legacy: np.ndarray, count: int) -> tuple[tuple[IntentDisplay | None, ...], ...]:
        result = []
        for enemy in range(count):
            slots = []
            for offset in legacy_layout._ENEMY_INTENT_SLOT_OFFSETS:
                start = 67 + enemy * legacy_layout.ENEMY_FEATURES + offset
                onehot = legacy[start:start + 6]
                if not np.isin(onehot, (0, 1)).all() or int(onehot.sum()) != 1:
                    slots.append(None)
                    continue
                kind = legacy_layout.INTENT_TYPES[int(np.argmax(onehot))].name
                slots.append(IntentDisplay(kind, self._inverse(legacy[start + 6], 30), self._inverse(legacy[start + 7], 5)))
            result.append(tuple(slots))
        return tuple(result)

    def _fresh_prefix(self, combat: Any, legacy: np.ndarray) -> None:
        """Check public scalar/face fields without querying AI, piles or hooks."""
        if type(legacy) is not np.ndarray or legacy.dtype != np.float32 or legacy.shape != (217,) or not np.isfinite(legacy).all():
            fail("legacy", "current float32 legacy217 observation required")
        owner, state = combat.player, combat.current_player_state
        expected = ((0, owner.current_hp / owner.max_hp if owner.max_hp > 0 else 0),
                    (1, owner.block / 50), (2, state.energy / 10), (4, state.stars / 5))
        for index, value in expected:
            if legacy[index] != np.float32(np.clip(value, -1, 10)):
                fail("legacy", "upstream prefix is stale relative to current public resources", unavailable=True)
        for offset, power_id in enumerate(legacy_layout.PLAYER_POWERS):
            power = owner.powers.get(power_id)
            amount = power.amount if isinstance(power, PowerInstance) else 0
            if legacy[5 + offset] != np.float32(np.clip(amount / 20, -1, 10)):
                fail("legacy", "upstream prefix is stale relative to current public statuses", unavailable=True)
        if len(state.hand) > 10:
            fail("hand", "public hand exceeds unchanged action capacity")
        for index in range(10):
            start = 11 + index * 5
            if index >= len(state.hand):
                expected_card = (0, 0, 0, 0, 0)
            else:
                card = state.hand[index]
                if not isinstance(card, CardInstance):
                    fail("card.identity", "native public hand contains an unrecognized card")
                cid = legacy_layout._CARD_ID_TO_IDX.get(card.card_id)
                if cid is None:
                    fail("card.identity", "public hand identity is outside native prefix vocabulary")
                expected_card = ((cid + 1) / (legacy_layout.NUM_CARD_IDS + 1), max(0, card.cost) / 5,
                                 (card.base_damage or 0) / 50, (card.base_block or 0) / 50, int(card.is_attack))
            if not np.array_equal(legacy[start:start + 5], np.clip(np.array(expected_card, dtype=np.float32), -1, 10)):
                fail("legacy", "upstream prefix is stale relative to current public hand", unavailable=True)
        if len(combat.enemies) > 5:
            fail("enemy.identity", "public enemy roster exceeds unchanged action capacity")
        for index, enemy in enumerate(combat.enemies):
            expected_enemy = (int(enemy.is_alive), enemy.current_hp / enemy.max_hp if enemy.max_hp else 0, enemy.block / 50)
            start = 67 + index * legacy_layout.ENEMY_FEATURES
            if not np.array_equal(legacy[start:start + 3], np.clip(np.array(expected_enemy, dtype=np.float32), -1, 10)):
                fail("legacy", "upstream prefix is stale relative to current public enemies", unavailable=True)
            for offset, name in enumerate(("VULNERABLE", "WEAK", "STRENGTH")):
                power = enemy.powers.get(getattr(PowerId, name))
                amount = power.amount if isinstance(power, PowerInstance) else 0
                if legacy[start + legacy_layout._ENEMY_POWERS_OFFSET + offset] != np.float32(np.clip(amount / 10, -1, 10)):
                    fail("legacy", "upstream prefix is stale relative to current public enemy statuses", unavailable=True)

    def _capture(self, combat: Any, legacy: np.ndarray) -> tuple[NativePublicDisplay, tuple]:
        self._fresh_prefix(combat, legacy)
        maximum = self._inverse(legacy[3], 10)
        if maximum is None:
            fail("build.max_energy", "published maximum energy is clipped or not exactly recoverable", unavailable=True)
        owner, state = combat.player, combat.current_player_state
        owners = (owner, *combat.enemies)
        powers = []
        for creature in owners:
            # In this Python backend genuine PowerInstance objects in this map
            # model status icons. Private bookkeeping payloads are not statuses.
            # Only the unchanged reviewed profiles certify amount visibility.
            for power in creature.powers.values():
                if not isinstance(power, PowerInstance):
                    continue
                name = power.power_id.name
                if name not in self.provider.contract.catalog["mechanics"]["power"]:
                    raise PublicStateError(Issue("unsupported", "UNREVIEWED_MECHANIC", "power.identity", "native status visibility/mechanic is not reviewed", identity=name))
                powers.append(PowerDisplay(creature, power))
        own_powers = tuple(view.power for view in powers if view.owner is owner)
        costs = []
        for card in state.hand:
            energy, stars = reviewed_effective_costs(card, own_powers, tuple(state.relics))
            costs.append(CostDisplay(card, owner, energy, stars))
        # The 217-vector omits intent types, aliases empty/unknown slots and clips
        # magnitudes. Recovering its visible subset is not a completeness proof.
        # No AI/current_move/NextMove alias is used to fill the missing channel.
        terminal = bool(combat.is_over) and all(not enemy.is_alive for enemy in combat.enemies)
        enemies = tuple(EnemyDisplay(enemy, () if terminal else None) for enemy in combat.enemies)
        choice = combat.pending_choice
        from sts2_env.core.selection import PendingCardChoice
        if choice is not None and type(choice) is not PendingCardChoice:
            fail("choice.active", "native chooser display contract is not reviewed", unavailable=True)
        order = tuple(choice.options) if choice is not None else None
        display = NativePublicDisplay(combat, owner, combat.turn_count, enemies, tuple(powers), owners,
                                      tuple(costs), choice=choice, choice_order=order, max_energy=maximum)
        return display, self._partial_intents(legacy, len(enemies))

    def observe(self, legacy: np.ndarray | None = None, mask: np.ndarray | None = None,
                *, decision_owner: str = "ppo_combat") -> LiveObservation:
        """Refresh from native public fields; retain every attempted outcome."""
        self.attempts += 1
        display, history, partial = None, None, ()
        run_state = player_state = combat = choice_seen = None
        turn = None
        try:
            if not self.enabled:
                fail("source", "explicit live-source opt-in required", unavailable=True)
            if len(self.ledger.records) >= self.ledger.capacity:
                raise PublicStateError(Issue("unavailable", "CAPACITY", "history", "public snapshot ledger capacity reached; no eviction", self.attempts, self.ledger.capacity))
            run_state = self.manager.run_state
            combat = self.manager.get_combat_state()
            player_state = run_state.player
            if combat is None:
                self.ledger.capture_noncombat(run_state, player_state)
                fail("source", "outside combat; public inventory baseline captured without acting", unavailable=True)
            state = combat.current_player_state
            if state.player_state is not player_state or state.creature is not combat.player:
                fail("build.decision_owner", "manager and native persistent owner do not match")
            turn = combat.turn_count
            history = self.ledger.for_combat(run_state, state, combat)
            choice = combat.pending_choice
            if choice is not None:
                # Native PendingCardChoice options are the currently offered
                # agent-visible list used by unchanged action indices 1..114.
                from sts2_env.core.selection import PendingCardChoice
                if type(choice) is not PendingCardChoice:
                    fail("choice.active", "native chooser type is not reviewed", unavailable=True)
                choice_seen = SeenChoice(choice, tuple(choice.options), tuple(option.card for option in choice.options),
                                         tuple(sorted(choice.selected_indices)), choice.purpose)
            display, partial = self._capture(combat, legacy)
            room = self.manager.current_room
            kinds = {RoomType.MONSTER: "hallway", RoomType.ELITE: "elite", RoomType.BOSS: "boss"}
            if room is None or room.room_type not in kinds:
                fail("build.encounter", "current native combat room kind is unavailable", unavailable=True)
            run = PublicRunContext(run_state.current_act_index + 1, run_state.total_floor, kinds[room.room_type], decision_owner)
            result = self.encoder.encode(self.provider.project(combat, legacy, mask, display=display, run=run, history=history))
        except PublicStateError as error:
            result = self._failed(error.issue)
        except Exception:
            issues = (Issue("unsupported", "INVALID_VALUE", "source", "unexpected source failure; caller must stop"),)
            self._outcomes.append(("unsupported", issues))
            if len(self.ledger.records) < self.ledger.capacity:
                self.ledger.records.append(SeenDecision(self.attempts, run_state, player_state, combat, turn, choice_seen, "unsupported", issues))
            raise
        self._outcomes.append((result.status, result.issues))
        if len(self.ledger.records) < self.ledger.capacity:
            self.ledger.records.append(SeenDecision(self.attempts, run_state, player_state, combat, turn, choice_seen, result.status, result.issues))
        return LiveObservation(self.attempts, result, display, history, partial)

    def coverage(self) -> dict:
        """Return all-attempt denominators and public failure reasons, no objects."""
        counts = {status: 0 for status in ("supported", "unavailable", "unsupported")}
        reasons: dict[tuple, int] = {}
        for status, issues in self._outcomes:
            counts[status] += 1
            for issue in issues:
                key = (issue.status, issue.code, issue.field, issue.reason, issue.identity)
                reasons[key] = reasons.get(key, 0) + 1
        return {"attempts": self.attempts, **counts, "retained_snapshots": len(self.ledger.records),
                "reasons": [{"status": key[0], "code": key[1], "field": key[2], "reason": key[3],
                             "identity": key[4], "count": count} for key, count in reasons.items()]}
