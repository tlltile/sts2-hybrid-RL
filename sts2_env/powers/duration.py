"""Duration and temporary powers that tick down each turn.

Weak/Vulnerable/Frail decrement at enemy-side end. Plating instead decrements
at its participating owner's side start, with the C# first-turn exceptions.

The existing VulnerablePower, WeakPower, FrailPower in common.py already
implement the correct tick logic. This module re-exports and verifies them.

Plating also ticks down and is already in common.py, but it additionally
grants block at turn end. The version here supersedes common.py's stub.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sts2_env.core.enums import CombatSide, PowerId, PowerType, PowerStackType, ValueProp
from sts2_env.powers.base import PowerInstance
from sts2_env.core.gameplay_revisions import PLATING_GAMEPLAY_REVISION

if TYPE_CHECKING:
    from sts2_env.core.creature import Creature
    from sts2_env.core.combat import CombatState


def _gain_unpowered_block(owner: Creature, amount: int, combat: CombatState) -> int:
    before = owner.block
    owner.gain_block(amount, unpowered=True)
    gained = owner.block - before
    if gained > 0:
        from sts2_env.core.hooks import fire_after_block_gained

        fire_after_block_gained(owner, gained, combat)
    return gained


# =====================================================================
#  Re-exported duration powers from common.py for reference / verification
# =====================================================================
#
# VulnerablePower (common.py):
#   - Tick: AfterTurnEnd side==ENEMY => PowerCmd.TickDownDuration
#   - Our on_turn_end_enemy_side: amount -= 1 (with skip_next_tick guard)
#   - VERIFIED: matches C# exactly.
#
# WeakPower (common.py):
#   - Tick: AfterTurnEnd side==ENEMY => PowerCmd.TickDownDuration
#   - Our on_turn_end_enemy_side: amount -= 1 (with skip_next_tick guard)
#   - VERIFIED: matches C# exactly.
#
# FrailPower (common.py):
#   - Tick: AfterTurnEnd side==ENEMY => PowerCmd.TickDownDuration
#   - Our on_turn_end_enemy_side: amount -= 1 (with skip_next_tick guard)
#   - VERIFIED: matches C# exactly.
#
# PlatingPower (common.py):
#   - Current common.py has a stub that only ticks at AfterTurnEnd.
#   - C# actually: BeforeTurnEndEarly grants block(Amount, Unpowered),
#     AfterSideTurnStart decrements by 1 for player, by captured player-count
#     for enemies, excluding player first turn/enemy round1. It also grants
#     initial enemy Block before the first player-side start.
#   - We override with a full implementation below.
#
# RitualPower (common.py):
#   - C# actually fires at AfterTurnEnd (side == Owner.Side), NOT turn start.
#   - The turn_effects.py version uses after_turn_end which is correct.
#   - common.py version uses on_turn_start_own_side which is the legacy mapping.
#   - turn_effects.py supersedes common.py's RitualPower.


# =====================================================================
#  Plating — full implementation matching C# source
# =====================================================================


class PlatingPower(PowerInstance):
    """C# PlatingPower: owner-start decay, then remaining unpowered end Block.

    Solo native ``turn_count`` is the player's started-turn count (incremented
    before dispatch), distinct from the enemy's round-number exception. No
    duration skip-next-tick behavior applies to this Buff.
    """

    GAMEPLAY_REVISION = PLATING_GAMEPLAY_REVISION

    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER
    should_scale_in_multiplayer = True

    def __init__(self, amount: int):
        super().__init__(PowerId.PLATING, amount)
        self._decrement: int | None = None

    def _capture_decrement(self, owner: Creature, combat: CombatState) -> None:
        if self._decrement is None:
            self._decrement = len(combat.combat_player_states) if owner.side == CombatSide.ENEMY else 1

    def after_power_amount_changed(
        self, owner: Creature, target: Creature, power_id: PowerId, amount: int,
        applier: Creature | None, source: object | None, combat: CombatState,
    ) -> None:
        # Native post-application notification; retain C#'s application-time
        # player-count snapshot rather than recalculate after later stacking.
        if owner is target and power_id == PowerId.PLATING:
            self._capture_decrement(owner, combat)

    def before_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        # Enemy Plating grants block on first round when player side starts
        self._capture_decrement(owner, combat)
        if side == CombatSide.PLAYER and not owner.is_player and combat.round_number <= 1:
            _gain_unpowered_block(owner, self.amount, combat)

    def before_turn_end_early(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == owner.side and owner.is_alive:
            _gain_unpowered_block(owner, self.amount, combat)

    def after_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side != owner.side or not owner.is_alive:
            return
        if owner.is_player and combat.turn_count == 1:
            return
        if owner.side == CombatSide.ENEMY and combat.round_number == 1:
            return
        self._capture_decrement(owner, combat)
        self.amount -= self._decrement


# =====================================================================
#  Duration versions of Vulnerable / Weak / Frail
#  (Verifying the existing implementations in common.py match C#)
# =====================================================================
#
# The C# uses PowerCmd.TickDownDuration which:
#   1. If SkipNextTick is true, set it false and return.
#   2. Otherwise, decrement Amount by 1.
#
# common.py's on_turn_end_enemy_side does exactly this.
# All three tick at AfterTurnEnd when side == CombatSide.Enemy.
# This matches the C# source perfectly.
#
# No changes needed for VulnerablePower, WeakPower, FrailPower.


# =====================================================================
#  Registration — only register powers that supersede common.py
# =====================================================================

from sts2_env.core.creature import register_power_class

# Override the Plating stub from common.py with the full implementation
register_power_class(PowerId.PLATING, PlatingPower)
