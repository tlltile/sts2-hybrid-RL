import pytest

from scripts.compare_hp_runs import paired_statistics


def row(seed, win, hp_lost):
    return dict(seed=seed, run_seed=seed+1, starting_hp=40, scenario="fixture", win=win,
                hp_lost=hp_lost, final_hp=40-hp_lost, turns=3, decisions=9, timeout=False)


def test_paired_statistics_align_cases_and_count_discordant_outcomes():
    control = dict(episodes=[row(300000,True,10),row(300001,False,40)])
    curriculum = dict(episodes=[row(300001,True,20),row(300000,True,5)])
    result = paired_statistics(control,curriculum)[0]
    assert result["win_rate_difference_pp"] == 50
    assert result["difference_hp_lost"] == -12.5
    assert result["curriculum_only_wins"] == 1 and result["control_only_wins"] == 0
    assert result["both_win"] == 1 and result["neither_win"] == 0


def test_pairing_rejects_duplicates_missing_cases_and_different_internal_seeds():
    original = row(300000,True,10)
    with pytest.raises(ValueError, match="Duplicated"):
        paired_statistics(dict(episodes=[original,original]), dict(episodes=[original]))
    with pytest.raises(ValueError, match="Unmatched"):
        paired_statistics(dict(episodes=[original]), dict(episodes=[row(300001,True,10)]))
    with pytest.raises(ValueError, match="Internal"):
        paired_statistics(dict(episodes=[original]), dict(episodes=[dict(original,run_seed=999)]))
