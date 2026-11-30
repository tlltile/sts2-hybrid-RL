"""Source-backed F4 units and bounded synthetic combat fixtures; no coverage."""
from pathlib import Path
import hashlib
from types import SimpleNamespace as NS

import pytest

from sts2_env.cards.factory import create_card
from sts2_env.cards import registry
from sts2_env.core.creature import Creature
from sts2_env.core.enums import CardId, ValueProp, RoomType
from sts2_env.relics.base import RelicId
from sts2_env.relics.uncommon import PenNib
from sts2_env.relics.pen_nib_contract import PEN_NIB_GAMEPLAY_REVISION, PEN_NIB_REFERENCE_SHA256


@pytest.fixture
def unit():
    owner = Creature(80, is_player=True)
    enemy = Creature(500)
    a, b = create_card(CardId.STRIKE_IRONCLAD), create_card(CardId.STRIKE_IRONCLAD)
    a.owner = b.owner = owner
    play = []
    owner.combat_state = NS(combat_player_state_for=lambda who: NS(play=play) if who is owner else None)
    return NS(owner=owner, enemy=enemy, a=a, b=b, play=play, relic=PenNib(RelicId.PEN_NIB))


def mult(f, card, *, dealer=None, props=ValueProp.MOVE):
    return f.relic.modify_damage_multiplicative(f.owner, dealer or f.owner, f.enemy, props, card)


def trigger(f):
    f.relic._attacks_played = 9
    f.relic.before_card_played(f.owner, f.a, None)


def test_reference_and_revision():
    path = Path(__file__).resolve().parents[1]/'decompiled/MegaCrit.Sts2.Core.Models.Relics/PenNib.cs'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PEN_NIB_REFERENCE_SHA256
    assert PenNib.GAMEPLAY_REVISION == PEN_NIB_GAMEPLAY_REVISION == 'pen-nib-source-binding-v1'


def test_exact_source_same_id_copy_and_unrelated_completion(unit):
    f=unit; trigger(f)
    assert f.a is not f.b and f.a.card_id == f.b.card_id
    f.b.instance_id=f.a.instance_id
    assert f.a==f.b  # Even structurally equal unit witnesses remain distinct sources.
    assert mult(f,f.a)==2 and mult(f,f.b)==1
    f.relic.after_card_played(f.owner,f.b,None)
    assert mult(f,f.a)==2
    f.relic.before_card_played(f.owner,f.b,None)
    assert f.relic._attacks_played==1 and mult(f,f.a)==2 and mult(f,f.b)==1
    f.relic.after_card_played(f.owner,f.a,None)
    assert f.relic._attack_to_double is None and mult(f,f.a)==1


def test_modulo_progression_and_owner_attack_only(unit):
    f=unit; skill=create_card(CardId.DEFEND_IRONCLAD);skill.owner=f.owner
    foreign=create_card(CardId.STRIKE_IRONCLAD);foreign.owner=Creature(80,is_player=True)
    for _ in range(21):
        f.relic.before_card_played(f.owner,skill,None)
        f.relic.before_card_played(f.owner,foreign,None)
    assert f.relic._attacks_played==0
    for n in range(1,22):
        f.relic.before_card_played(f.owner,f.a,None)
        assert f.relic._attacks_played==n%10
        assert mult(f,f.a)==(2 if n%10==0 else (2 if n%10==9 else 1))
        # Place non-trigger cards in Play to exclude C#'s preview branch.
        f.play[:]=[f.a]
        assert mult(f,f.a)==(2 if n%10==0 else 1)
        f.relic.after_card_played(f.owner,f.a,None)
        f.play.clear()


@pytest.mark.parametrize('counter,in_play,expected',[(8,False,1),(9,False,2),(9,True,1),(0,False,1)])
def test_readiness_preview_branches(unit,counter,in_play,expected):
    f=unit;f.relic._attacks_played=counter
    if in_play:f.play.append(f.a)
    assert mult(f,f.a)==expected
    # Same-ID copy in Play must not suppress the other copy's preview.
    if in_play:assert mult(f,f.b)==2


def test_readiness_null_pile_and_bound_source_precedence(unit):
    f=unit;f.relic._attacks_played=9;f.a.owner=None
    assert mult(f,f.a)==2
    f.a.owner=f.owner;trigger(f);f.relic._attacks_played=9
    assert mult(f,f.b)==1  # A live binding takes priority over readiness.
    f.play.append(f.a)
    assert mult(f,f.a)==2  # Bound source doubles even in Play.


@pytest.mark.parametrize('props',[ValueProp.MOVE,ValueProp.UNPOWERED])
def test_damage_ownership_powered_and_null_source(unit,props):
    f=unit;trigger(f)
    pet=Creature(20);pet.is_osty=True;pet.pet_owner=f.owner
    foreign=Creature(20);other_pet=Creature(20);other_pet.is_osty=True;other_pet.pet_owner=foreign
    expected=2 if props.is_powered_attack() else 1
    assert mult(f,f.a,props=props)==expected
    assert mult(f,f.a,dealer=pet,props=props)==expected
    assert mult(f,f.a,dealer=foreign,props=props)==1
    assert mult(f,f.a,dealer=other_pet,props=props)==1
    assert mult(f,None,props=props)==1
    assert f.relic.modify_damage_multiplicative(f.owner,None,f.enemy,props,f.a)==1


@pytest.fixture
def combat():
    from tests.test_relic_uncommon_turn_counter_block_hooks_parity import _make_ironclad_combat
    c=_make_ironclad_combat(['PenNib'],seed=42)
    c.enemies[0].max_hp=c.enemies[0].current_hp=500
    c.enemies[0].block=0
    c.energy=50
    return c


def install(c, *ids):
    cards=[create_card(i) for i in ids]
    for card in cards:card.owner=c.player
    c.hand[:]=cards
    c.current_player_state.draw.clear();c.discard_pile.clear()
    return cards


def pen(c):
    return next(r for r in c.relics if isinstance(r,PenNib))


def test_real_multihit_repeat_and_combat_termination(combat):
    c=combat;relic=pen(c);a,=install(c,CardId.TWIN_STRIKE)
    relic._attacks_played=9;hp=c.enemies[0].current_hp
    assert c.play_card(0,0)
    assert hp-c.enemies[0].current_hp==20 and relic._attacks_played==0
    assert relic._attack_to_double is None
    a,=install(c,CardId.STRIKE_IRONCLAD);a.base_replay_count=1
    relic._attacks_played=8;hp=c.enemies[0].current_hp
    assert c.play_card(0,0)
    assert hp-c.enemies[0].current_hp==18 and relic._attacks_played==0
    a,=install(c,CardId.STRIKE_IRONCLAD);relic._attacks_played=9;c.enemies[0].current_hp=1
    assert c.play_card(0,0) and c.is_over and c.player_won
    assert relic._attack_to_double is None


@pytest.mark.parametrize('inner_id',[CardId.STRIKE_IRONCLAD,CardId.DEFEND_IRONCLAD])
def test_nested_attack_or_skill_keeps_outer_binding(combat,monkeypatch,inner_id):
    c=combat;relic=pen(c);outer,inner=install(c,CardId.BASH,inner_id)
    original=registry._CARD_EFFECTS[CardId.BASH];seen=[]
    def nested(card,combat,target):
        assert relic._attack_to_double is card
        assert combat.auto_play_card(inner,target=target)
        assert relic._attack_to_double is card
        assert combat.active_card_source is card
        seen.append(inner)
        original(card,combat,target)
    monkeypatch.setitem(registry._CARD_EFFECTS,CardId.BASH,nested)
    relic._attacks_played=9;hp=c.enemies[0].current_hp
    assert c.play_card(0,0)
    assert hp-c.enemies[0].current_hp==(22 if inner_id==CardId.STRIKE_IRONCLAD else 16)
    assert seen==[inner] and relic._attack_to_double is None
    assert any(e.card is outer for e in c._card_play_finished_entries_combat)
    assert any(e.card is inner for e in c._card_play_finished_entries_combat)


@pytest.mark.parametrize('autoplay',[False,True])
def test_pending_choice_retains_binding_until_matching_completion(combat,autoplay):
    c=combat;relic=pen(c);a,=install(c,CardId.HEADBUTT)
    for identity in (CardId.STRIKE_IRONCLAD,CardId.DEFEND_IRONCLAD):
        card=create_card(identity);card.owner=c.player;c.discard_pile.append(card)
    relic._attacks_played=9
    assert (c.auto_play_card(a,target=c.enemies[0]) if autoplay else c.play_card(0,0))
    assert c.pending_choice is not None and relic._attack_to_double is a
    assert c.resolve_pending_choice(0)
    assert c.pending_choice is None and relic._attack_to_double is None
    assert any(e.card is a for e in c._card_play_finished_entries_combat)


def test_native_acquisition_retained_instance_counter_and_new_run():
    from sts2_env.run.run_manager import RunManager
    from sts2_env.run.reward_objects import RelicReward
    mgr=RunManager(seed=42,character_id='Ironclad');p=mgr.run_state.player
    RelicReward(p.player_id,'PEN_NIB').select(mgr)
    relic=next(r for r in p.relic_objects if isinstance(r,PenNib))
    relic._attacks_played=7
    for expected_counter in (7,8):
        mgr._enter_combat(RoomType.MONSTER)
        c=mgr.get_combat_state()
        assert pen(c) is relic and relic._attacks_played==expected_counter and relic._attack_to_double is None
        a,=install(c,CardId.STRIKE_IRONCLAD)
        assert a.owner is c.player
        for enemy in c.enemies:enemy.current_hp=0
        c.enemies[0].current_hp=1
        assert c.play_card(0,0) and c.is_over and c.player_won
        mgr._resolve_combat_end()
        assert relic._attack_to_double is None
        assert relic._attacks_played==expected_counter+1
    fresh=RunManager(seed=42,character_id='Ironclad');q=fresh.run_state.player
    q.obtain_relic('PEN_NIB');other=next(r for r in q.relic_objects if isinstance(r,PenNib))
    assert other is not relic and other._attacks_played==0 and other._attack_to_double is None
