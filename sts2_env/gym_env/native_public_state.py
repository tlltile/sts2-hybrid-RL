"""Opt-in read-only projection of native combat onto the reviewed public contract.

UI/display and public-event inputs are explicit source boundaries. No native AI,
concealed draw pile, private history/counter, cost hook or RNG is queried here.
This is not an environment, replay collector or acquired-build training adapter.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any

import numpy as np

from sts2_env.relics.base import RelicInstance
from .structured_public_contract import PublicFact, SupportContract, load_contract


@dataclass(frozen=True)
class Issue:
    status: str
    code: str
    field: str
    reason: str
    actual: int | None = None
    limit: int | None = None
    identity: str | None = None


class PublicStateError(Exception):
    """A deterministic public failure, never a formatted native object."""

    def __init__(self, issue: Issue):
        super().__init__(issue.reason)
        self.issue = issue


def fail(field: str, reason: str, *, unavailable: bool = False) -> None:
    raise PublicStateError(Issue(
        "unavailable" if unavailable else "unsupported",
        "UNAVAILABLE" if unavailable else "INVALID_VALUE", field, reason,
    ))


@dataclass(frozen=True)
class IntentDisplay:
    kind: str
    damage: int | None = None
    hits: int | None = None


@dataclass(frozen=True)
class EnemyDisplay:
    enemy: object
    intents: tuple[IntentDisplay, ...] | None
    phase: str | None = None
    slow_percent: int | None = None


@dataclass(frozen=True)
class PowerDisplay:
    owner: object
    power: object


@dataclass(frozen=True)
class CostDisplay:
    """Exact current displayed cost, bound to card/owner, not a predicted cost.

    The provider requires this independent public view for playable hand cards.
    The pure native resolver checks agreement; it never substitutes a guess.
    """

    card: object
    owner: object
    energy: int | None
    stars: int | None


@dataclass(frozen=True)
class RelicDisplay:
    relic: object
    owner: object
    enabled: int | None = None
    used_up: int | None = None


@dataclass(frozen=True)
class PublicRunContext:
    act: int
    floor: int
    encounter: str
    decision_owner: str = "ppo_combat"


@dataclass(frozen=True)
class PublicEvent:
    """An observed logical play/turn event, not a copied native history entry.

    card_start/card_end are paired logical card activations, not individual hits.
    Replay/multi-play event interpretation must be verified by a future collector.
    """

    kind: str
    player_state: object
    combat: object
    subject: object | None = None
    card_type: str | None = None


@dataclass(frozen=True)
class CardBaseline:
    """An observed persistent face linked by public history to this exact copy."""

    card: object
    damage: int
    block: int
    energy: int
    stars: int
    upgrade_level: int = 0


@dataclass(frozen=True)
class PublicHistory:
    player_state: object
    combat: object
    turn: int
    events: tuple[PublicEvent, ...]
    complete_combat: bool = False
    complete_relics: tuple[object, ...] = ()
    baselines: tuple[CardBaseline, ...] = ()

    def counter(self, key: str, subject: object) -> int | None:
        """Derive reviewed counters from explicit lifetime/instance-bound events."""
        events = tuple(e for e in self.events if e.player_state is self.player_state)
        if key in ("happy_flower_turn_phase", "pen_nib_attack_phase"):
            if not any(item is subject for item in self.complete_relics):
                return None
            starts = [i for i, e in enumerate(events) if e.kind == "relic_acquired" and e.subject is subject]
            if len(starts) != 1:
                return None
            tail = events[starts[0] + 1:]
            if any(e.kind in ("relic_enabled", "relic_disabled") and e.subject is subject for e in tail):
                return None
            if key == "happy_flower_turn_phase":
                return sum(e.kind == "turn_start" for e in tail) % 3
            return sum(e.kind == "card_start" and e.card_type == "ATTACK" for e in tail) % 10
        if not self.complete_combat:
            return None
        current = tuple(e for e in events if e.combat is self.combat)
        anchors = [i for i, e in enumerate(current) if e.kind == "combat_start"]
        if len(anchors) != 1:
            return None
        current = current[anchors[0]:]
        turn_starts = [i for i, e in enumerate(current) if e.kind == "turn_start"]
        if not turn_starts:
            return None
        turn = current[turn_starts[-1] + 1:]
        if not any(e.kind in ("power_present", "power_applied") and e.subject is subject for e in current):
            return None
        if key == "ringing_card_starts_this_turn":
            return sum(e.kind == "card_start" for e in turn)
        if key == "juggling_attacks_this_turn":
            # Application during an unresolved card can initialize and increment
            # the native counter differently; do not approximate that branch.
            depth = 0
            witnessed = False
            for event in current:
                if event.kind == "card_start":
                    depth += 1
                elif event.kind == "card_end":
                    depth -= 1
                elif event.kind in ("power_present", "power_applied") and event.subject is subject:
                    if depth:
                        return None
                    witnessed = True
            if not witnessed or depth:
                return None
            if any(e.kind == "turn_end" for e in turn):
                return 0
            return sum(e.kind == "card_start" and e.card_type == "ATTACK" for e in turn)
        return None

    def settled(self) -> int | None:
        if not self.complete_combat:
            return None
        events = tuple(e for e in self.events if e.combat is self.combat and e.player_state is self.player_state)
        anchors = [i for i, e in enumerate(events) if e.kind == "combat_start"]
        if len(anchors) != 1:
            return None
        events = events[anchors[0]:]
        stack: list[object] = []
        for event in events:
            if event.kind == "card_start":
                stack.append(event.subject)
            elif event.kind == "card_end":
                if not stack or stack.pop() is not event.subject:
                    return None
        return int(not stack)


@dataclass(frozen=True)
class CardRecord:
    facts: tuple[PublicFact, ...]
    modifiers: tuple[tuple[str, int], ...]
    parameters: tuple[tuple[str, int], ...]

    def values(self) -> dict[str, Any]:
        return {f.field: f.value if f.available else None for f in self.facts if f.public is True}

    def signature(self) -> tuple:
        """Exact public values/availability; sorting never uses scaled floats."""
        admitted = tuple(f for f in self.facts if f.public is True)
        return tuple((f.field, f.available, tuple(sorted(f.value)) if f.available and f.field in (
            "card.keywords", "card.tags", "card.modifiers", "card.parameters"
        ) else f.value if f.available else None) for f in sorted(admitted, key=lambda f: f.field) if f.field.startswith(("card.", "parameter."))) + (
            ("modifiers", self.modifiers), ("parameters", self.parameters),
        )


@dataclass(frozen=True)
class PublicDrawSnapshot:
    """A complete unordered public view; contains no native draw references."""

    combat: object
    owner: object
    turn: int
    cards: tuple[CardRecord, ...]


@dataclass(frozen=True)
class NativePublicDisplay:
    """Trusted display boundary; callers must supply current observed facts.

    No method constructs this from AI/private counters. Complete power owners
    means their public status lists are complete, not their private dictionaries.
    """

    combat: object
    owner: object
    turn: int
    enemies: tuple[EnemyDisplay, ...]
    powers: tuple[PowerDisplay, ...]
    complete_power_owners: tuple[object, ...]
    costs: tuple[CostDisplay, ...] = ()
    choice: object | None = None
    choice_order: tuple[object, ...] | None = None
    draw: PublicDrawSnapshot | None = None
    relics: tuple[RelicDisplay, ...] = ()
    max_energy: int | None = None


@dataclass(frozen=True)
class PowerRecord:
    name: str
    amount: int
    counters: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class RelicRecord:
    name: str
    counters: tuple[tuple[str, int], ...] = ()
    enabled: int | None = None
    used_up: int | None = None


@dataclass(frozen=True)
class EnemyRecord:
    name: str
    values: tuple[int, int, int, int]
    phase: str | None
    intents: tuple[IntentDisplay, ...]


@dataclass(frozen=True)
class PotionRecord:
    name: str
    target: str
    usage: str


@dataclass(frozen=True)
class CandidateRecord:
    card: CardRecord
    pile: str
    selected: int
    eligible: int


@dataclass(frozen=True)
class ProjectedState:
    legacy: np.ndarray
    mask: np.ndarray
    zones: tuple[tuple[CardRecord, ...] | None, ...]
    candidates: tuple[CandidateRecord, ...]
    choice_values: tuple[int, ...]
    choice_tokens: tuple[str, ...]
    context: tuple[int | None, ...]
    context_tokens: tuple[str, str]
    enemies: tuple[EnemyRecord, ...]
    powers: tuple[tuple[PowerRecord, ...], ...]
    relics: tuple[RelicRecord, ...]
    potions: tuple[PotionRecord | None, ...]
    potion_capacity: int


@dataclass(frozen=True)
class ProjectionResult:
    status: str
    state: ProjectedState | None
    issues: tuple[Issue, ...] = ()


def _name(value: Any) -> str:
    return value.name if hasattr(value, "name") else value


def _capacity(contract: SupportContract, name: str, count: int) -> None:
    decision = contract.assess_capacity(name, count)
    if decision.status != "supported":
        raise PublicStateError(Issue(decision.status, decision.code, name, "public capacity exceeded", count, decision.limit))


def _check(contract: SupportContract, facts: tuple[PublicFact, ...], namespace: str | None = None, name: str = "") -> None:
    for fact in facts:
        result = contract.assess_fact(fact)
        if result is not None and result.status == "unsupported":
            raise PublicStateError(Issue(result.status, result.code, result.field or namespace or "public", "public field outside reviewed contract", identity=name or None))
    if namespace:
        result = contract.assess_mechanic(namespace, name, facts)
        if result.status != "supported":
            raise PublicStateError(Issue(result.status, result.code, result.field or namespace, "mechanic requirements not established", identity=name))


def _f(key: str, value: Any, evidence: str = "display", *, scope: str | None = None) -> PublicFact:
    return PublicFact(key, value, evidence, available=value is not None, complete=True, scope=scope)


def reviewed_effective_costs(card: Any, powers: tuple[Any, ...], relics: tuple[Any, ...]) -> tuple[int | None, int | None]:
    """Pure native precedence for public face costs under reviewed no-op hooks.

    Reads only the two named current-star-cost overrides used by the native cost
    function. They represent a current visible card price, not a private counter.
    Every actual cost-modifying hook is rejected without invoking it.
    """
    for actor in (*powers, *relics):
        for method in ("modify_card_cost", "modify_star_cost"):
            implementation = inspect.getattr_static(actor, method, None)
            permitted = getattr(RelicInstance, method, None) if isinstance(actor, RelicInstance) else None
            if implementation is not None and implementation is not permitted:
                fail("card.effective_energy_cost", "unreviewed public cost hook")
    energy = None if card.has_energy_cost_x or card.is_unplayable else max(0, card.cost)
    stars = None
    if not card.has_star_cost_x and not card.is_unplayable:
        missing = object()
        price = card.combat_vars.get("_turn_star_cost_override", missing)
        if price is missing:
            price = card.combat_vars.get("_combat_star_cost_override", card.star_cost)
        if type(price) is not int:
            fail("card.effective_star_cost", "malformed current public star cost")
        stars = max(0, price)
    return energy, stars


class NativePublicStateProvider:
    """Read native public zones and bind them to an explicit current display."""

    def __init__(self, *, enabled: bool = False, contract: SupportContract | None = None):
        self.enabled = enabled
        self.contract = contract or load_contract()

    def project(
        self, combat: Any, legacy: np.ndarray, mask: np.ndarray, *,
        display: NativePublicDisplay | None, run: PublicRunContext | None,
        history: PublicHistory | None = None,
    ) -> ProjectionResult:
        try:
            if not self.enabled:
                fail("provider", "explicit opt-in required", unavailable=True)
            return ProjectionResult("supported", self._project(combat, legacy, mask, display, run, history))
        except PublicStateError as error:
            return ProjectionResult(error.issue.status, None, (error.issue,))

    def _project(self, combat: Any, legacy: np.ndarray, mask: np.ndarray, display: NativePublicDisplay | None,
                 run: PublicRunContext | None, history: PublicHistory | None) -> ProjectedState:
        c = self.contract
        if type(legacy) is not np.ndarray or legacy.shape != (217,) or legacy.dtype != np.float32 or not np.isfinite(legacy).all() or (np.abs(legacy) > 10).any() or (legacy < -1).any():
            fail("legacy", "incoming native clipped float32 prefix required")
        if type(mask) is not np.ndarray or mask.shape != (115,) or not np.isin(mask, (0, 1)).all() or not mask.any():
            fail("actions", "valid incoming native 115 mask required")
        if display is None or run is None:
            fail("display", "current public display and run context required", unavailable=True)
        owner = combat.player
        state = combat.current_player_state
        if len(combat.combat_player_states) != 1 or owner is not combat.primary_player or state.creature is not owner:
            fail("build.decision_owner", "single native owner binding required")
        if display.combat is not combat or display.owner is not owner or display.turn != combat.turn_count or display.choice is not combat.pending_choice:
            fail("display", "stale or wrong-owner display binding")
        if display.max_energy is None:
            fail("build.max_energy", "displayed maximum energy required; native property invokes hooks", unavailable=True)
        if run.decision_owner == "rule_strategy" or (run.decision_owner == "rule_combat_choice" and combat.pending_choice is None):
            fail("build.decision_owner", "declared decision ownership is outside this combat decision")
        if combat.allies or state.orb_queue is not None:
            fail("build.decision_owner", "allies/orbs outside reviewed support")
        if history is not None and (history.player_state is not state.player_state or history.combat is not combat or history.turn != combat.turn_count):
            fail("history", "wrong-owner/combat or stale public history")
        if history is not None and history.complete_combat and history.settled() is None:
            fail("history", "complete public combat history has invalid anchors or play pairing", unavailable=True)
        enemies = tuple(combat.enemies)
        _capacity(c, "enemies", len(enemies))
        if len(display.enemies) != len(enemies) or any(view.enemy is not enemy for view, enemy in zip(display.enemies, enemies)):
            fail("enemy.list_known", "complete ordered enemy display required", unavailable=True)
        owners = (owner, *enemies)
        if any(not any(item is creature for item in display.complete_power_owners) for creature in owners):
            fail("power.list_known", "complete public status lists required", unavailable=True)
        if any(not any(item is creature for creature in owners) for item in display.complete_power_owners):
            fail("power.list_known", "status completeness refers to a different owner")
        public_powers: list[list[Any]] = [[] for _ in owners]
        for view in display.powers:
            index = next((i for i, creature in enumerate(owners) if creature is view.owner), None)
            if index is None or view.owner.powers.get(view.power.power_id) is not view.power:
                fail("power.identity", "power display owner/instance mismatch")
            if any(p.power_id == view.power.power_id for p in public_powers[index]):
                fail("power.identity", "duplicate displayed power")
            public_powers[index].append(view.power)
        for powers in public_powers:
            _capacity(c, "powers_per_owner", len(powers))
        power_records = []
        for index, powers in enumerate(public_powers):
            records = []
            for power in sorted(powers, key=lambda p: _name(p.power_id)):
                name = _name(power.power_id)
                counters = []
                if name == "SLOW":
                    value = display.enemies[index - 1].slow_percent if index else None
                    if value is None:
                        fail("counter.slow_display_percent", "public Slow display unavailable", unavailable=True)
                    counters.append(("slow_display_percent", value))
                if name in ("JUGGLING", "RINGING"):
                    key = "juggling_attacks_this_turn" if name == "JUGGLING" else "ringing_card_starts_this_turn"
                    value = history.counter(key, power) if history is not None and index == 0 else None
                    if value is None:
                        fail("counter." + key, "owner/instance-bound complete public combat history required", unavailable=True)
                    counters.append((key, value))
                facts = (_f("power.identity", name), _f("power.amount", power.amount))
                for key, value in counters:
                    facts += (_f("counter." + key, value, "display" if key == "slow_display_percent" else "history_combat"),)
                if name == "ILLUSION":
                    phase = display.enemies[index - 1].phase if index else None
                    facts += (_f("enemy.phase", phase),)
                _check(c, facts, "power", name)
                records.append(PowerRecord(name, power.amount, tuple(counters)))
            power_records.append(tuple(records))
        relics = tuple(state.relics)
        _capacity(c, "relic_rows", len(relics))
        if len({id(relic) for relic in relics}) != len(relics):
            fail("relic.identity", "duplicate native relic object in owned inventory")
        if any(view.owner is not owner or not any(view.relic is relic for relic in relics) for view in display.relics):
            fail("relic.identity", "relic display refers to a different owner/inventory")
        relic_records = []
        settled = history.settled() if history else None
        for relic in relics:
            if getattr(relic, "owner", owner) is not owner:
                fail("relic.identity", "relic owner mismatch")
            name = _name(relic.relic_id)
            facts = (_f("relic.identity", name, "owned_inventory"), _f("relic.count", 1, "owned_inventory"))
            counters = []
            if name in ("HAPPY_FLOWER", "PEN_NIB"):
                key = "happy_flower_turn_phase" if name == "HAPPY_FLOWER" else "pen_nib_attack_phase"
                value = history.counter(key, relic) if history else None
                facts += (_f("counter." + key, value, "history_run"),)
                if value is not None:
                    counters.append((key, value))
                if name == "PEN_NIB":
                    facts += (_f("build.settled_card_resolution", settled, "history_combat"),)
                if any(view.relic is relic and view.enabled == 0 for view in display.relics):
                    fail("counter." + key, "disabled relic history requires a separately reviewed timing mapping", unavailable=True)
            _check(c, facts, "relic", name)
            # Do not infer enabled/is_used_up from accessible native fields.
            views = tuple(view for view in display.relics if view.relic is relic)
            if len(views) > 1 or (views and views[0].owner is not owner):
                fail("relic.identity", "relic display owner/instance mismatch")
            enabled = views[0].enabled if views else None
            used = views[0].used_up if views else None
            _check(c, (_f("relic.enabled", enabled), _f("relic.used_up", used)))
            relic_records.append(RelicRecord(name, tuple(counters), enabled, used))
        _capacity(c, "potions", state.max_potion_slots)
        if len(state.potions) > state.max_potion_slots:
            fail("potion.occupied", "native inventory exceeds public belt capacity")
        potion_records = []
        for slot in range(state.max_potion_slots):
            potion = state.potions[slot] if slot < len(state.potions) else None
            if potion is None:
                potion_records.append(None)
                continue
            if getattr(potion, "owner", owner) is not owner or potion.slot_index not in (-1, slot):
                fail("potion.identity", "potion owner/slot mismatch")
            name, target, usage = potion.potion_id, _name(potion.target_type), _name(potion.usage_type)
            _check(c, (_f("potion.identity", name, "owned_inventory"), _f("potion.target", target, "static_catalog"),
                       _f("potion.usage", usage, "static_catalog"), _f("potion.slot_available", 1), _f("potion.occupied", 1)), "potion", name)
            potion_records.append(PotionRecord(name, target, usage))
        enemy_records = []
        for enemy, view in zip(enemies, display.enemies):
            if view.intents is None:
                fail("intent.type", "complete displayed intents unavailable", unavailable=True)
            _capacity(c, "intents", len(view.intents))
            facts = (_f("enemy.identity", enemy.monster_id), _f("enemy.phase", view.phase))
            _check(c, facts)
            for intent in view.intents:
                if intent.kind in ("ATTACK", "MULTI_ATTACK") and (intent.damage is None or intent.hits is None):
                    fail("intent.damage", "displayed attack lacks exact damage/hit data", unavailable=True)
                _check(c, (_f("intent.type", intent.kind), _f("intent.damage", intent.damage), _f("intent.hits", intent.hits)))
            enemy_records.append(EnemyRecord(enemy.monster_id, (enemy.current_hp, enemy.max_hp, enemy.block, int(enemy.is_alive)), view.phase, view.intents))
        # These zones are public native inventories. Never access state.draw,
        # combat.draw_pile, all_piles, AI, RNG or private play/history fields.
        native_zones = (tuple(state.player_state.deck), tuple(state.hand), None,
                        tuple(state.discard), tuple(state.exhaust), tuple(state.play))
        _capacity(c, "hand", len(native_zones[1]))
        # Native combat scope copies are distinct from persistent cards. Validate
        # public zones independently; never expose private deck-origin pointers.
        combat_cards = [card for zone in native_zones[1:] if zone is not None for card in zone]
        if len({id(card) for card in combat_cards}) != len(combat_cards):
            fail("zone.count", "one native instance occurs in multiple public combat slots")
        if len({id(card) for card in native_zones[0]}) != len(native_zones[0]):
            fail("zone.count", "one native instance occurs twice in persistent inventory")
        if any(view.owner is not owner or not any(view.card is card for card in native_zones[1]) for view in display.costs):
            fail("card.effective_energy_cost", "cost display refers to a different owner/hand")
        draw_cards = None
        if display.draw is not None:
            draw = display.draw
            if draw.combat is not combat or draw.owner is not owner or draw.turn != combat.turn_count:
                fail("zone.known", "stale or wrong-owner public draw view")
            draw_cards = draw.cards
            for record in draw_cards:
                if not isinstance(record, CardRecord):
                    fail("zone.known", "public draw snapshot must contain admitted card records")
                tags = tuple(fact for fact in record.facts if fact.public is True and fact.field == "card.tags")
                if len(tags) != 1 or c.assess_fact(tags[0]).status != "supported":
                    fail("card.tags", "complete public draw descriptor unavailable", unavailable=True)
        strike_count = None
        if draw_cards is not None:
            strike_count = sum("STRIKE" in record.values()["card.tags"] for record in draw_cards)
            strike_count += sum(any(_name(tag) == "STRIKE" for tag in card.tags) for zone in native_zones[1:] if zone is not None for card in zone)
        context = (run.act, run.floor, owner.current_hp, owner.max_hp, owner.block, state.energy,
                   display.max_energy, state.stars, combat.turn_count, strike_count, settled)
        context_facts = tuple(_f(field, value, "complete_public_pile" if field == "build.strike_count" else "history_combat" if field == "build.settled_card_resolution" else "display",
                                 scope="all_combat_zones" if field == "build.strike_count" else None)
                              for field, value in zip(c.manifest["group_fields"]["context_values"], context))
        _check(c, context_facts + (_f("build.encounter", run.encounter), _f("build.decision_owner", run.decision_owner, "declared_mode")))
        if draw_cards is not None:
            for record in draw_cards:
                _check(c, record.facts + context_facts, "card", record.values().get("card.identity", "<OOV>"))
        zones = []
        for index, cards in enumerate(native_zones):
            zones.append(draw_cards if index == 2 else tuple(self._card(card, owner, state.player_state, index == 0,
                          index == 1, tuple(public_powers[0]), relics, display, history, context_facts) for card in cards))
        candidates = []
        choice = combat.pending_choice
        if choice is None:
            choice_values, choice_tokens = (0, 0, 0, 0, 0), ("<NONE>", "<NONE>", "<NONE>")
        else:
            if display.choice_order is None:
                fail("choice.active", "visible native chooser ordering required", unavailable=True)
            options = display.choice_order
            _capacity(c, "candidates", len(options))
            if len(options) != len(choice.options) or any(a is not b for a, b in zip(options, choice.options)):
                fail("choice.active", "display order does not match native action indices")
            selected = frozenset(choice.selected_indices)
            if any(type(i) is not int or not 0 <= i < len(options) for i in selected) or not 0 <= choice.min_choices <= choice.max_choices:
                fail("choice.minimum", "invalid native selection bounds/indices")
            multi = choice.max_choices != 1 or choice.min_choices != 1
            confirm = len(selected) >= choice.min_choices or (choice.allow_skip and not selected)
            expected = np.zeros(115, dtype=np.uint8)
            expected[0] = confirm
            for i, option in enumerate(options):
                eligible = not multi or i in selected or len(selected) < choice.max_choices
                expected[i + 1] = eligible
                card = self._card(option.card, owner, state.player_state, False, False, tuple(public_powers[0]), relics, display, history, context_facts)
                pile = "persistent" if option.source_pile == "deck" else option.source_pile
                _check(c, (_f("choice.source_pile", pile),))
                candidates.append(CandidateRecord(card, pile, int(i in selected), int(eligible)))
            if not np.array_equal(mask, expected):
                fail("actions", "native choice mask disagrees with public chooser semantics")
            piles = {candidate.pile for candidate in candidates}
            source = "generated" if piles == {"generated"} else "combat_hand" if piles == {"hand"} else "combat_pile"
            choice_values = (1, choice.min_choices, choice.max_choices, int(choice.allow_skip), int(confirm))
            choice_tokens = ("multi" if multi else "single", choice.purpose, source)
        return ProjectedState(legacy.copy(), mask.copy(), tuple(zones), tuple(candidates), choice_values, choice_tokens,
                              context, (run.encounter, run.decision_owner), tuple(enemy_records), tuple(power_records),
                              tuple(relic_records), tuple(potion_records), state.max_potion_slots)

    def _card(self, card: Any, owner: Any, persistent: Any, persistent_role: bool, hand: bool,
              powers: tuple[Any, ...], relics: tuple[Any, ...], display: NativePublicDisplay,
              history: PublicHistory | None, context: tuple[PublicFact, ...]) -> CardRecord:
        c = self.contract
        card_owner = getattr(card, "owner", None)
        if (card_owner is not None and card_owner is not owner and card_owner is not persistent) or (not persistent_role and card_owner is persistent):
            fail("card.identity", "card owner mismatch")
        name = _name(card.card_id)
        profile = c.catalog["mechanics"]["card"].get(name)
        if profile is None:
            raise PublicStateError(Issue("unsupported", "UNREVIEWED_MECHANIC", "card.identity", "public card mechanic not reviewed", identity=name))
        if type(card.upgraded) not in (bool, int) or card.upgraded not in (0, 1):
            fail("card.upgrade_level", "upgrade level outside reviewed profile")
        upgrade = int(card.upgraded)
        static = profile["static_public"]
        keywords = set(card.keywords)
        if card.single_turn_retain:
            keywords.add("retain")
        if card.is_sly:
            keywords.add("sly")
        if card.base_replay_count:
            fail("card.parameters", "public replay count has no reviewed parameter")
        modifiers = tuple(sorted([("enchantment:" + key, value) for key, value in card.enchantments.items()] +
                                 ([("affliction:" + card.affliction, card.affliction_amount)] if card.affliction else [])))
        _capacity(c, "modifiers_per_card", len(modifiers))
        _capacity(c, "keywords_per_card", len(keywords))
        tags = tuple(sorted(_name(tag) for tag in card.tags))
        _capacity(c, "tags_per_card", len(tags))
        for key, value in modifiers:
            _check(c, (_f("card.modifier_amount", value, "owned_inventory"),), "modifier", key)
        parameters = []
        for key in profile["parameters"]:
            source = {"draw_count": "cards", "vulnerable_stacks": "vulnerable", "scaling_base": "calc_base",
                      "strike_damage_per": "extra_damage", "progress_increment": "increase", "hit_count": "repeat"}.get(key)
            if key == "upgrade_all":
                value = upgrade
            elif key == "exhaust_count":
                value = 1
            elif key == "hit_count" and name == "TWIN_STRIKE":
                value = 2
            else:
                value = card.effect_vars.get(source)
                if value is None:
                    fail("parameter." + key, "public effect parameter missing", unavailable=True)
            parameters.append((key, value))
        parameters = tuple(sorted(parameters))
        _capacity(c, "parameters_per_card", len(parameters))
        energy, stars = None, None
        if hand:
            views = tuple(view for view in display.costs if view.card is card)
            if len(views) != 1 or views[0].owner is not owner:
                fail("card.effective_energy_cost", "one current owner/card-bound public cost view required", unavailable=True)
            if any(value is not None and (type(value) is not int or value < 0) for value in (views[0].energy, views[0].stars)):
                fail("card.effective_energy_cost", "displayed cost must use nonnegative integer units")
            energy, stars = reviewed_effective_costs(card, powers, relics)
            if (energy, stars) != (views[0].energy, views[0].stars):
                fail("card.effective_energy_cost", "public displayed price does not match reviewed pure native projection")
        baselines = tuple(item for item in history.baselines if item.card is card) if history else ()
        if len(baselines) > 1:
            fail("card.combat_damage_progress", "ambiguous public copy baseline")
        baseline = baselines[0] if baselines else None
        if baseline is not None and any(type(value) is not int or value < 0 for value in (
            baseline.damage, baseline.block, baseline.energy, baseline.stars, baseline.upgrade_level,
        )):
            fail("card.combat_damage_progress", "invalid public copy baseline units")
        if baseline is not None and baseline.upgrade_level != upgrade:
            baseline = None
        damage, block = card.base_damage or 0, card.base_block or 0
        # Reviewed public unmodified face values, not runtime factory calls.
        base_stats = {
            "STRIKE_IRONCLAD": ((6, 0), (9, 0)), "DEFEND_IRONCLAD": ((0, 5), (0, 8)),
            "BASH": ((8, 0), (10, 0)), "BODY_SLAM": ((0, 0), (0, 0)),
            "PERFECTED_STRIKE": ((6, 0), (6, 0)), "RAMPAGE": ((9, 0), (9, 0)),
            "ARMAMENTS": ((0, 5), (0, 5)), "POMMEL_STRIKE": ((9, 0), (10, 0)),
            "SHRUG_IT_OFF": ((0, 8), (0, 11)), "TRUE_GRIT": ((0, 7), (0, 9)),
            "TWIN_STRIKE": ((5, 0), (7, 0)), "WHIRLWIND": ((5, 0), (8, 0)),
            "SWORD_BOOMERANG": ((3, 0), (3, 0)),
        }
        reference_damage, reference_block = base_stats[name][upgrade]
        # Persistent and combat scopes have independent faces. Container membership
        # and private deck_version links are not public baseline evidence.
        persistent_stats = (baseline.damage, baseline.block, baseline.energy, baseline.stars) if baseline else None
        permanent = (None, None, None, None) if persistent_stats is None else (
            persistent_stats[0] - reference_damage, persistent_stats[1] - reference_block,
            persistent_stats[2] - static["printed_energy_cost"][upgrade],
            persistent_stats[3] - static["printed_star_cost"][upgrade],
        )
        # No matching by allocation IDs or guessing a persistent counterpart.
        progress_damage = damage - baseline.damage if baseline else None
        progress_block = block - baseline.block if baseline else None
        numbers = (upgrade, static["printed_energy_cost"][upgrade], static["printed_star_cost"][upgrade],
                   None if card.has_energy_cost_x or card.is_unplayable else max(0, card.cost),
                   None if card.has_star_cost_x or card.is_unplayable else card.star_cost, energy, stars,
                   int(card.has_energy_cost_x), int(card.has_star_cost_x), int(card.is_unplayable), damage, block,
                   permanent[0], permanent[1], progress_damage, progress_block, permanent[2], permanent[3])
        facts = (_f("card.identity", name, "owned_inventory"), _f("card.type", _name(card.card_type)),
                 _f("card.target", "<NONE>" if _name(card.target_type) == "NONE" else _name(card.target_type)))
        for field, value in zip(c.manifest["group_fields"]["card_values"], numbers):
            evidence = "static_catalog" if ".printed_" in field else "owned_inventory" if ".effective_" not in field else "display"
            facts += (_f(field, value, evidence),)
        facts += (_f("card.keywords", tuple(sorted(keywords)), "owned_inventory"), _f("card.tags", tags, "owned_inventory"),
                  _f("card.modifiers", tuple(key for key, _ in modifiers), "owned_inventory"),
                  _f("card.parameters", tuple(key for key, _ in parameters), "owned_inventory"))
        facts += tuple(_f("parameter." + key, value, "owned_inventory") for key, value in parameters)
        _check(c, facts + context, "card", name)
        return CardRecord(facts, modifiers, parameters)
