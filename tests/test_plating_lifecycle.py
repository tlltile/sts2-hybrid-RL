"""Bounded Plating source parity and native-dispatch regression; no coverage."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

import sts2_env.cards
import sts2_env.powers
from sts2_env.core.creature import Creature, get_power_class
from sts2_env.core.enums import CombatSide, PowerId, ValueProp
from sts2_env.core.hooks import (fire_before_side_turn_start, fire_after_side_turn_start,
                                fire_before_turn_end, fire_after_turn_end)
from sts2_env.core.rng import Rng
from sts2_env.core.gameplay_revisions import (
    GAMEPLAY_REVISION, GAMEPLAY_COMPONENTS, PLATING_GAMEPLAY_REVISION,
    PLATING_REFERENCE_SHA256, CARD_SUPPORT_CONTRACT, gameplay_revisions_match,
)
from sts2_env.powers.base import PowerInstance
from sts2_env.powers.duration import PlatingPower
from tests.test_combat_card_lifecycle import scoped

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def bounded_rng(monkeypatch,request):
    if request.node.name=='test_native_consecutive_solo_turns_no_extra_block_or_tick':
        return  # Sole bounded native fixture: existing component seed42.
    monkeypatch.setattr(Rng,'__init__',lambda *_a,**_k:pytest.fail('Seed-free Plating test constructed RNG'))


@pytest.fixture
def f():
    f=scoped();f.combat.turn_count=1
    f.player.powers.clear();f.enemy.powers.clear();f.state.relics.clear()
    f.player.block=f.enemy.block=0
    return f


def test_source_registration_and_aggregate_revision():
    assert get_power_class(PowerId.PLATING) is PlatingPower
    assert PlatingPower.GAMEPLAY_REVISION==PLATING_GAMEPLAY_REVISION=='plating-owner-start-v1'
    assert GAMEPLAY_COMPONENTS==('pen-nib-source-binding-v1','plating-owner-start-v1','dense-vegetation-ai-rng-binding-v1')
    assert GAMEPLAY_REVISION=='pen-nib-source-binding-v1+plating-owner-start-v1+dense-vegetation-ai-rng-binding-v1'
    assert hashlib.sha256((ROOT/'decompiled/MegaCrit.Sts2.Core.Models.Powers/PlatingPower.cs').read_bytes()).hexdigest()==PLATING_REFERENCE_SHA256
    assert gameplay_revisions_match()


def test_original_unmodified_failing_witness_now_passes(tmp_path):
    path=ROOT/'output/phase7d2_readiness_v1/test_plating_blocker.py'
    old=hashlib.sha256(path.read_bytes()).hexdigest()
    spec=importlib.util.spec_from_file_location('original_plating_probe',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Redirect only the probe's output variable, never its source or old evidence.
    module.OUT=tmp_path
    module.test_enemy_plating_owner_start_decay_matches_checked_in_reference()
    record=json.loads((tmp_path/'plating_blocker.json').read_text())
    assert record['reference_parity'] and record['observed_python']==record['expected_from_csharp']
    assert record['observed_python']==dict(after_owner_start=5,block_at_owner_end=5,after_enemy_end=5)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==old


@pytest.mark.parametrize('player',[True,False])
def test_first_turn_exceptions_and_other_side_does_not_tick(f,player):
    owner=f.player if player else f.enemy;c=f.combat
    owner.apply_power(PowerId.PLATING,6)
    side=owner.side;other=CombatSide.ENEMY if player else CombatSide.PLAYER
    fire_after_side_turn_start(other,c)
    assert owner.get_power_amount(PowerId.PLATING)==6
    fire_after_side_turn_start(side,c)
    assert owner.get_power_amount(PowerId.PLATING)==6
    fire_before_turn_end(side,c)
    assert owner.block==6
    fire_after_turn_end(CombatSide.ENEMY,c)
    assert owner.get_power_amount(PowerId.PLATING)==6


def test_player_first_started_turn_is_not_inferred_from_round(f):
    c=f.combat;c.round_number=4;c.turn_count=1
    f.player.apply_power(PowerId.PLATING,3)
    fire_after_side_turn_start(CombatSide.PLAYER,c)
    assert f.player.get_power_amount(PowerId.PLATING)==3
    c.turn_count=2
    fire_after_side_turn_start(CombatSide.PLAYER,c)
    assert f.player.get_power_amount(PowerId.PLATING)==2


def test_initial_enemy_block_once_per_native_boundary(f):
    c=f.combat;f.enemy.apply_power(PowerId.PLATING,6)
    fire_before_side_turn_start(CombatSide.PLAYER,c)
    assert f.enemy.block==6
    fire_after_side_turn_start(CombatSide.PLAYER,c)
    assert f.enemy.block==6
    c.round_number=2
    fire_before_side_turn_start(CombatSide.PLAYER,c)
    assert f.enemy.block==6


@pytest.mark.parametrize('player',[True,False])
def test_owner_start_progression_expiration_no_legacy_end_tick(f,player):
    c=f.combat;owner=f.player if player else f.enemy
    owner.apply_power(PowerId.PLATING,3)
    power=owner.powers[PowerId.PLATING];power.skip_next_tick=True  # Not a duration power.
    for round_number,remaining in ((2,2),(3,1),(4,0)):
        c.round_number=c.turn_count=round_number;owner.block=0
        fire_after_side_turn_start(owner.side,c)
        assert owner.get_power_amount(PowerId.PLATING)==remaining
        fire_before_turn_end(owner.side,c)
        assert owner.block==remaining
        fire_after_turn_end(CombatSide.ENEMY,c)
        assert owner.get_power_amount(PowerId.PLATING)==remaining
    assert PowerId.PLATING not in owner.powers


def test_plating_stacking_uses_current_amount_then_expires(f):
    c=f.combat;c.turn_count=c.round_number=2
    f.player.apply_power(PowerId.PLATING,2);old=f.player.powers[PowerId.PLATING]
    f.player.apply_power(PowerId.PLATING,3)
    assert f.player.powers[PowerId.PLATING] is old
    fire_after_side_turn_start(CombatSide.PLAYER,c)
    fire_before_turn_end(CombatSide.PLAYER,c)
    assert old.amount==4 and f.player.block==4


def test_unpowered_block_bypasses_dexterity_frail_and_fires_juggernaut_once(f,monkeypatch):
    c=f.combat;f.enemy.current_hp=100
    class OnlyTarget:
        def choice(self, values):
            assert len(values)==1
            return values[0]
    monkeypatch.setattr(type(c),'combat_targets_rng',property(lambda self:OnlyTarget()))
    for pid,amount in ((PowerId.PLATING,4),(PowerId.DEXTERITY,10),(PowerId.FRAIL,2),(PowerId.JUGGERNAUT,5)):
        f.player.apply_power(pid,amount)
    fire_after_side_turn_start(CombatSide.PLAYER,c)  # First turn, no decay or Block.
    assert f.player.block==0
    fire_before_turn_end(CombatSide.PLAYER,c)
    assert f.player.block==4 and f.enemy.current_hp==95
    fire_after_turn_end(CombatSide.ENEMY,c)
    assert f.player.block==4 and f.enemy.current_hp==95


def test_damage_consumes_block_without_sts1_hit_decay(f):
    from sts2_env.core.damage import apply_damage
    c=f.combat;f.player.apply_power(PowerId.PLATING,3)
    fire_before_turn_end(CombatSide.PLAYER,c)
    hp=f.player.current_hp
    first=apply_damage(f.player,4,ValueProp.MOVE,c,f.enemy)
    second=apply_damage(f.player,2,ValueProp.MOVE,c,f.enemy)
    assert first.blocked==3 and second.blocked==0 and f.player.current_hp==hp-3
    assert f.player.get_power_amount(PowerId.PLATING)==3


def test_inactive_owner_does_not_tick_or_gain_end_block(f):
    f.enemy.apply_power(PowerId.PLATING,3);f.enemy.current_hp=0
    f.combat.round_number=2
    fire_after_side_turn_start(CombatSide.ENEMY,f.combat)
    fire_before_turn_end(CombatSide.ENEMY,f.combat)
    assert f.enemy.get_power_amount(PowerId.PLATING)==3 and f.enemy.block==0


def test_wrong_plating_registration_fails_even_without_pen_nib(monkeypatch):
    from sts2_env.gym_env.card_coverage_logging import check_public_support
    from sts2_env.gym_env.card_selection_observation import CardSelectionUnsupported
    monkeypatch.setattr(PlatingPower,'GAMEPLAY_REVISION','old')
    assert not gameplay_revisions_match()
    with pytest.raises(CardSelectionUnsupported):
        check_public_support(['BURNING_BLOOD'],gameplay_revision=GAMEPLAY_REVISION,support_contract=CARD_SUPPORT_CONTRACT)


def test_native_consecutive_solo_turns_no_extra_block_or_tick():
    from sts2_env.core.combat import CombatState
    from sts2_env.cards.ironclad import create_ironclad_starter_deck
    from sts2_env.monsters.state_machine import MonsterAI,MoveState
    c=CombatState(player_hp=80,player_max_hp=80,deck=create_ironclad_starter_deck(),rng_seed=42,character_id='Ironclad')
    enemy=Creature(100,side=CombatSide.ENEMY)
    ai=MonsterAI({'IDLE':MoveState('IDLE',lambda c:None,[],follow_up_id='IDLE')},'IDLE')
    c.add_enemy(enemy,ai)
    c.player.apply_power(PowerId.PLATING,3);enemy.apply_power(PowerId.PLATING,3)
    c.start_combat()
    assert c.turn_count==1 and c.player.get_power_amount(PowerId.PLATING)==3
    assert enemy.get_power_amount(PowerId.PLATING)==3 and enemy.block==3
    c.end_player_turn()
    assert c.turn_count==2 and c.player.get_power_amount(PowerId.PLATING)==2
    assert enemy.get_power_amount(PowerId.PLATING)==3 and enemy.block==3
    c.end_player_turn()
    assert c.turn_count==3 and c.player.get_power_amount(PowerId.PLATING)==1
    assert enemy.get_power_amount(PowerId.PLATING)==2 and enemy.block==2
    c.end_player_turn()
    assert PowerId.PLATING not in c.player.powers
    assert enemy.get_power_amount(PowerId.PLATING)==1 and enemy.block==1
