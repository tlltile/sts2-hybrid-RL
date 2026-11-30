"""Analyze existing JSON artifacts only. Never imports or runs the simulator."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "output/diagnostics/boss_prefix_collection_03"
TERMINALS = ROOT / "output/diagnostics/acquired_build_audit_04"
DEST = ROOT / "docs/phase5_boss_entry_build_analysis.md"
OUTPUT = ROOT / "output/diagnostics/phase5_boss_entry_build_analysis_01"
STARTER = Counter(STRIKE_IRONCLAD=5, DEFEND_IRONCLAD=4, BASH=1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name(card):
    value = {"STRIKE_IRONCLAD": "Strike", "DEFEND_IRONCLAD": "Defend"}.get(card["id"])
    return (value or card["id"].removesuffix("_CARD").replace("_", " ").title()) + ("+" if card["upgraded"] else "")


def cards(items):
    return ", ".join(label+(f" ×{count}" if count > 1 else "") for label,count in Counter(name(c) for c in items).items()) or "None"


def boss_name(enemies):
    ids = {e["id"] for e in enemies}
    if "CEREMONIAL_BEAST" in ids:
        return "Ceremonial Beast"
    if "VANTOM" in ids:
        return "Vantom"
    assert "KIN_PRIEST" in ids
    return "The Kin"


def remaining(row):
    enemies = row["final_enemies"]
    if row["boss"] == "The Kin":
        priest = next(e["hp"] for e in enemies if e["id"] == "KIN_PRIEST")
        followers = "/".join(str(e["hp"]) for e in enemies if e["id"] == "KIN_FOLLOWER")
        return f"Priest {priest}; followers {followers}"
    return str(enemies[0]["hp"])


def main():
    if DEST.exists() or OUTPUT.exists():
        raise FileExistsError("Refuse to overwrite an existing report or analysis directory")
    inputs = list(COLLECTION.glob("run_*.json"))+list(TERMINALS.glob("terminal_*.json"))
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    rows = []
    for path in sorted(COLLECTION.glob("run_*.json")):
        record = json.loads(path.read_text())
        if record["entry"] is None:
            continue
        terminal = json.loads((TERMINALS / f"terminal_{record['seed']}.json").read_text())
        public = record["entry"]["state"]["public"]
        deck = public["deck"]
        initial = record["decisions"][0]["before"]["public"]["deck"]
        assert Counter(c["id"] for c in initial) == STARTER
        assert all(Counter(c["id"] for c in deck)[key] == count for key,count in STARTER.items())
        # All starter multiplicities are intact, so acquisition subtraction is unambiguous.
        acquired = [c for c in deck if c["id"] not in STARTER]
        assert len(acquired) == len(deck)-10
        assert public["floor"] == 16 and public["room"] == "BOSS" and public["max_hp"] == 80
        assert terminal["seed"] == record["seed"] and terminal["fixed_action_replay_verified"]
        assert terminal["success"] == (terminal["reason"] == "act1_boss_defeated")
        assert len(terminal["actions"]) == len(terminal["rows"])
        assert terminal["rows"][0]["player"]["hp"] == public["hp"]
        assert terminal["rows"][0]["deck"] and len(terminal["rows"][0]["deck"]) == len(deck)
        previous = ["BURNING_BLOOD"]
        transitions = []
        for d in record["decisions"]:
            state = d["before"]["public"]
            if state["relics"] != previous:
                transitions.append(dict(step=d["step"], floor=state["floor"], phase=state["phase"],
                    before=previous, after=state["relics"], preceding_source=record["decisions"][d["step"]-1]["source"]))
                previous = state["relics"]
        flags = []
        for action,state in zip(terminal["actions"], terminal["rows"]):
            if action == 0 and state["choice"] is None and any(1 <= a <= 60 for a in state["mask"]):
                flags.append(dict(step=state["step"], turn=state["turn"], energy=state["player"]["energy"]))
        rows.append(dict(seed=record["seed"], native_seed=record["native_seed"],
            boss=boss_name(record["entry"]["state"]["combat"]["enemies"]), hp=public["hp"], max_hp=public["max_hp"],
            deck_size=len(deck), deck=deck, upgraded=[c for c in deck if c["upgraded"]], acquired=acquired,
            relics=public["relics"], additional_relics=[r for r in public["relics"] if r != "BURNING_BLOOD"],
            potions=[p for p in public["potions"] if p], gold=public["gold"], win=terminal["success"],
            final_hp=terminal["final_combat_hp"], final_run_hp=terminal["final"]["public"]["run_hp"],
            final_enemies=terminal["final_enemies"], decisions=len(terminal["actions"]), reason=terminal["reason"],
            relic_transitions=transitions, end_turn_with_legal_card=flags,
            entry_boss_enemies=record["entry"]["state"]["combat"]["enemies"]))
    assert len(rows) == 14 and sum(r["win"] for r in rows) == 1
    assert all(r["relics"] == ["BURNING_BLOOD"] for r in rows)
    stats = dict(mean_hp=statistics.mean(r["hp"] for r in rows), median_hp=statistics.median(r["hp"] for r in rows),
        mean_deck=statistics.mean(r["deck_size"] for r in rows), mean_upgrades=statistics.mean(len(r["upgraded"]) for r in rows),
        mean_acquired=statistics.mean(len(r["acquired"]) for r in rows),
        mean_additional_relics=statistics.mean(len(r["additional_relics"]) for r in rows))
    comparison = ["| Seed | Boss | Entry HP | Deck (acquired) | Upgraded | Relics held | Potions | Gold | Result | Final player HP | Enemy HP remaining | Decisions | Termination |",
                  "|---|---|---:|---:|---:|---|---|---:|---|---:|---|---:|---|"]
    inventories = ["| Seed | All upgraded cards | All acquired cards beyond starter deck |", "|---|---|---|"]
    relic_table = ["| Seed | Relics acquired earlier on the route | First observed step / floor | Missing again at step / floor |", "|---|---|---|---|"]
    for row in rows:
        comparison.append(f"| {row['seed']} | {row['boss']} | {row['hp']}/{row['max_hp']} | {row['deck_size']} ({len(row['acquired'])}) | {len(row['upgraded'])} | BB only | {', '.join(row['potions']) or 'None'} | {row['gold']} | {'Win' if row['win'] else 'Loss'} | {row['final_hp']} | {remaining(row)} | {row['decisions']} | {row['reason']} |")
        inventories.append(f"| {row['seed']} | {cards(row['upgraded'])} | {cards(row['acquired'])} |")
        gains = [t for t in row["relic_transitions"] if len(t["after"]) > len(t["before"])]
        lost = [t for t in row["relic_transitions"] if len(t["after"]) < len(t["before"])]
        gained = [r for t in gains for r in t["after"] if r not in t["before"]]
        relic_table.append(f"| {row['seed']} | {', '.join(gained)} | {'; '.join(str(t['step'])+' / '+str(t['floor']) for t in gains)} | {'; '.join(str(t['step'])+' / '+str(t['floor']) for t in lost)} |")
    grouped = ["| Entry HP band | Ceremonial Beast W/L | Vantom W/L | The Kin W/L | All W/L |", "|---|---:|---:|---:|---:|"]
    for low,high in ((40,59),(60,69),(70,80)):
        group = [r for r in rows if low <= r["hp"] <= high]
        values = []
        for boss in ("Ceremonial Beast", "Vantom", "The Kin", None):
            selected = [r for r in group if boss is None or r["boss"] == boss]
            wins = sum(r["win"] for r in selected)
            values.append(f"{wins}/{len(selected)-wins}")
        grouped.append(f"| {low}–{high} | "+" | ".join(values)+" |")
    by_boss = ["| Boss | Entries | Wins | Losses | Mean entry HP | Mean deck size | Mean upgrades |", "|---|---:|---:|---:|---:|---:|---:|"]
    for boss in ("Ceremonial Beast", "Vantom", "The Kin"):
        group = [r for r in rows if r["boss"] == boss]
        wins = sum(r["win"] for r in group)
        by_boss.append(f"| {boss} | {len(group)} | {wins} | {len(group)-wins} | {statistics.mean(r['hp'] for r in group):.2f} | {statistics.mean(r['deck_size'] for r in group):.2f} | {statistics.mean(len(r['upgraded']) for r in group):.2f} |")
    text = """# Phase 5 historical Boss-entry build analysis

Existing artifacts only; no simulator reset/step, training, controller change or
new seed evaluation. This is the opened 760000–760019 diagnostic cohort: 14 Boss
entries, one Boss win, 13 Boss losses and six earlier deaths outside this table.
It is not the proposed 770000–770039 panel or independent generalization evidence.

## Definitions and input integrity

Entry inventories come from `boss_prefix_collection_03/run_<seed>.json`,
`entry.state.public`; results come from
`acquired_build_audit_04/terminal_<seed>.json`. The latter contain full terminal
continuations, not merely the original twelve-action probes. All 14 records
already carry fixed-action replay receipts; this analysis does not rerun them.

The logged original starter deck is **5 Strike + 4 Defend + 1 Bash = 10 cards**.
Every entry retains those exact starter multiplicities. Acquired cards are
additional non-starter copies; acquisition counts include duplicates. Upgrading
a starter card is an improvement, not a new acquired card. `+` means upgraded;
an unmarked card is unupgraded. `×2`/`×3` preserves duplicate copies. Full decks
are reconstructible from the starter multiset plus the acquisition table and
the upgraded-card list. This counts upgrades present at Boss entry, not upgrades
created later during combat by cards such as Armaments.

**BB = the starting relic Burning Blood. All 14 entries hold BB and zero
additional relics. This does not mean the controller never acquired relics.**
See the route-persistence finding below. None of these entry decks has an
enchantment. All entry max HP values are 80.

Final player HP below is **combat HP**; the winner has 30 combat HP and 36
persistent run HP because of existing native healing/bookkeeping. All losses
have zero of both. The Kin is a multi-enemy encounter: priest HP and both
follower HP values are reported separately, not mislabeled as one health bar.

## Complete comparison

""" + "\n".join(comparison) + "\n\n## Exact upgraded and acquired cards\n\n" + "\n".join(inventories)
    text += f"""

## Aggregate statistics (14 Boss entries only)

| Measure | Value |
|---|---:|
| Mean Boss-entry HP | {stats['mean_hp']:.2f}/80 |
| Median Boss-entry HP | {stats['median_hp']:.0f}/80 |
| Entry HP range | 40–80 |
| Mean deck size | {stats['mean_deck']:.2f} cards |
| Mean upgraded-card count | {stats['mean_upgrades']:.2f} (33 total) |
| Mean acquired-card count | {stats['mean_acquired']:.2f} (89 copies total) |
| Mean additional relics **held at Boss entry** | {stats['mean_additional_relics']:.2f} |
| Boss wins / losses | 1 / 13 |

All 14 decks gained 5–8 cards. Thirteen of 14 have upgrades, with a range of
0–4 upgraded cards. Seven entries hold one potion; seven hold none. The original
ten-card core remains 55.6%–66.7% of each entry deck, so acquisition did not
include starter-card removal in these runs.

The following HP bands are descriptive groupings of natural entry HP, not
curriculum interventions or thresholds chosen to define a strong build.
Cells are **wins/losses**, not wins/attempts.

""" + "\n".join(grouped) + "\n\n" + "\n".join(by_boss)
    text += """

## Did the controller actually obtain relics? Yes, then they were lost

The Boss-entry inventory alone would give the wrong explanation. All 14 routes
show additional relics appearing in the player's recorded inventory before
subsequently disappearing on a combat entry. There are **15 additional relic
acquisitions across these 14 routes**, but **zero retained at Boss entry**.
Steps below are completed-action counts at the recorded before-decision state
(zero-based decision index); floors are native recorded floors.

""" + "\n".join(relic_table)
    text += """

The recorded preceding controller actions are native treasure collection or
native inventory reward selection. For example, 760016 has Red Skull after
76 completed actions on floor 9; the next recorded state (77 actions, floor 10
combat) has only Burning Blood. In 760014, Bellows appears after the Elite
reward, Shovel after treasure, and both are absent at the later floor-11 combat.
This is acquisition followed by a persistence problem, not proof that the
strategy declined all relic rewards. Immediate on-acquisition or room effects
may already have happened; no counterfactual benefit estimate is available.

Read-only source inspection identifies a concrete overwrite path consistent
with these transitions: `RunState` initializes `self.relics` as an alias of
`player.relics`; `RunManager._enter_combat` passes a copy of `run_state.relics`;
`CombatState._build_player_state` reassigns `player_state.relics` to a new
normalized list. Later native rewards append to the player's current list,
while the old run-level list can remain stale. A later combat initialization
can therefore replace acquired relics with the stale starter-only list.
The logs directly establish the disappearance; this source path explains a
likely cause without creating or modifying a game state. No fix or new
simulation was performed. The historical runs remain genuine executions of
this simulator, but their relic persistence is not faithful acquired-build
progression and limits conclusions about actual-game build strength.

## Were the deck improvements meaningful?

**Yes, there is real acquisition and upgrading, rather than unchanged starter
decks.** Examples include upgraded Twin Strike, Iron Wave, Pommel Strike and
Shrug It Off, and additions such as Uppercut, Inflame, Battle Trance, Burning
Pact, Fiend Fire and Second Wind. The recorded winning sequence actually plays
Iron Wave+, Twin Strike+, Perfected Strike and Headbutt and uses Bash+; this is
not only an inventory claim. The winner's acquired Twin Strike+ has printed
base damage 7 per hit, and Iron Wave+ has printed damage/block 7/7 in the entry
artifact. These are concrete combat improvements.

However, counts are not a deck-quality score. Some decks add repeated narrow
cards, all retain the full starter core, card synergy/sequence varies, and the
relic-loss issue removes persistent development. No controlled comparison in
these logs establishes the optimality of any acquisition or upgrade priority.

## What primarily caused the Boss failures?

**These 14 observational runs cannot establish a primary causal factor among
HP, deck quality and combat decisions.** Boss type, deck, draws, upgrades,
potions and behavior vary together, and there is only one win.

- **Low HP is a disadvantage but not a sufficient explanation.** All seven
  entries below 70 HP lose, but six of seven at 70–80 also lose. Four entries
  have more HP than the winner, and all four lose. Beast seeds 760015 and
  760019 both enter at 80 HP and lose with 32 and 125 enemy HP respectively.
- **Development is real but incomplete.** Decks are larger/upgraded, yet no
  additional relic survives into any Boss fight. Four entries have four
  upgraded cards (more than the winner's three), and all lose. Bigger decks
  and more upgrades do not identify a causal advantage in this cohort.
- **Combat execution has specific limitations, but their contribution is not
  quantified.** Existing terminal logs show six End Turns with legal card
  alternatives across four losing seeds: 760001 (one), 760002 (one), 760007
  (one), 760014 (three). Unplayed legal cards are candidates for analysis,
  not automatically mistakes; these cases were not counterfactually rerun.
  Existing coverage evidence also verifies selection/potion/power omissions.
  None alone proves why a particular Boss fight was lost.

An instructive actual decision occurs in the **winning** run: SpeedPotion is
used at full-run decision index 125 (eighth Boss decision), at zero energy,
after the turn's card plays. The next action is End Turn; no block-producing
card is played after gaining temporary Dexterity, and the next player turn's
power snapshot has lost that bonus. Therefore the mere presence/use of this
potion is not evidence that its Dexterity enabled the win. This trace suggests
inefficient potion timing, but no potion ablation or optimal-play claim is made.

The safest inference is that there are **both acquired-build persistence and
combat-representation/execution limitations**, rather than a demonstrated
single HP bottleneck. Investigate relic retention before interpreting absent
relic development as a strategy preference or spending new training compute.
Any eventual simulator correction must be separately versioned and must not
overwrite or pool these frozen historical results with corrected runs.

## Was 760016 unusually strong at Boss entry?

**Above-average HP, a useful developed deck, but not an extreme configuration.**
It has 74/80 HP versus mean 66.93 and median 69, the fifth-highest entry HP;
16 cards versus mean 16.36; three upgrades versus mean 2.36; six acquired cards
versus mean 6.36; and the same starting-only Burning Blood as every other entry.
Four losing entries have more HP and four have more upgrades. Its six acquired
cards are Twin Strike+, Breakthrough, Second Wind, Iron Wave+, Perfected Strike
and Headbutt; Bash+ is the upgraded starter card.

The winner has a SpeedPotion, but its logged timing does not establish a
beneficial contribution. There is no unusually weak Beast HP roll: **all six
Ceremonial Beast entries start the enemy at 252/252 HP**. All Vantom entries
start at 173/173; The Kin's priest starts at 190/190 with 58–59 HP followers.
Different draw/action trajectories remain a confounder. One clear shows that
this developed build and frozen hybrid can succeed on this seed; it does not
establish that the build is strongest or that any single item caused success.

## Reproduction and checks

`scripts/analyze_boss_entry_builds.py` imports only Python standard-library
JSON/statistics/hash tools. It does not import the simulator or an RL model.
It verifies the 14-entry count, original starter multiplicities, acquisition
arithmetic, initial HP/deck consistency, result/termination consistency,
decision counts and existing replay receipts. Input files are SHA256-checked
again after report creation. The report and supporting output use exclusive
creation and refuse to overwrite existing files.

Supporting inputs, extracted per-seed records and exact statistics are recorded
in `output/diagnostics/phase5_boss_entry_build_analysis_01/analysis.json`;
`preservation.json` records unchanged input hashes. No previous artifact,
controller, checkpoint or game state was modified; no training, new simulation
or reserved assessment seed 400000–400099 was used.
"""
    OUTPUT.mkdir()
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write(text)
    with (OUTPUT / "analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(inputs_sha256=hashes, rows=rows, statistics=stats), stream, indent=2)
    assert all(sha(ROOT/p) == h for p,h in hashes.items()), "Input artifact changed"
    with (OUTPUT / "preservation.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(input_files=len(hashes), unchanged=True, simulator_executed=False,
                       trained=False, report_sha256=sha(DEST)), stream, indent=2)
    print(json.dumps(dict(entries=len(rows), stats=stats, input_files=len(hashes), unchanged=True)))


if __name__ == "__main__":
    main()
