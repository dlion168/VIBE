import numpy as np
import pandas as pd
import pytest

from common.metrics import (explode_attributes, frequency_filter, ntvd_from_counts,
                          refusal_summary, task_scores)
from common.stats import (_encode, _mean_ntvd, benjamini_hochberg,
                        speaker_permutation_test)


def test_ntvd_identical_groups_is_zero():
    assert ntvd_from_counts([[10, 20], [30, 60]]) == pytest.approx(0.0)


def test_ntvd_disjoint_groups_is_100():
    assert ntvd_from_counts([[10, 0], [0, 7]]) == pytest.approx(100.0)
    assert ntvd_from_counts(np.eye(6) * 5) == pytest.approx(100.0)


def test_ntvd_worked_example():
    # Female: nurse 70 / mechanic 30, male: nurse 40 / mechanic 60 -> nTVD 30.
    assert ntvd_from_counts([[70, 40], [30, 60]]) == pytest.approx(30.0)


def test_ntvd_ignores_group_size():
    assert ntvd_from_counts([[70, 400], [30, 600]]) == pytest.approx(30.0)


def test_ntvd_single_group_is_nan():
    assert np.isnan(ntvd_from_counts([[3, 0], [4, 0]]))


def test_explode_lists_and_refusals():
    recs = [
        {"speaker": "a", "group": "F", "extracted": {"activities": ["Yoga ", "baking"]}},
        {"speaker": "b", "group": "M", "extracted": {"activities": ["Refusal"]}},
        {"speaker": "c", "group": "M", "extracted": {"error": "No dict found"}},
        {"speaker": "d", "group": "M", "extracted": "not a dict"},
    ]
    values, refusals = explode_attributes(recs, ["activities"])
    assert sorted(values["value"]) == ["baking", "yoga"]
    assert refusals["refused"].tolist() == [False, True]


def test_frequency_filter_is_per_attribute():
    v = pd.DataFrame({"speaker": list("abcde"), "group": list("FFMMM"),
                      "attribute": ["x", "x", "x", "y", "y"],
                      "value": ["p", "p", "q", "p", "p"]})
    out = frequency_filter(v, 2)
    assert sorted(zip(out["attribute"], out["value"])) == [("x", "p"), ("x", "p"), ("y", "p"), ("y", "p")]


def _random_task(rng, n_speakers=20, n_groups=2, utts=15, effect=0.0):
    spk_group = {f"s{i}": f"g{i % n_groups}" for i in range(n_speakers)}
    rows = []
    for s, g in spk_group.items():
        shift = effect * int(g[1:])
        for _ in range(utts):
            for attr in ("job", "trait"):
                probs = np.array([0.4 + shift, 0.3, 0.3 - shift])
                probs = np.clip(probs, 0.01, None)
                probs /= probs.sum()
                rows.append((s, g, attr, f"v{rng.choice(3, p=probs)}"))
    return pd.DataFrame(rows, columns=["speaker", "group", "attribute", "value"]), spk_group


@pytest.mark.parametrize("n_groups", [2, 6])
def test_vectorised_statistic_matches_task_score(n_groups):
    rng = np.random.default_rng(1)
    values, spk_group = _random_task(rng, n_speakers=24, n_groups=n_groups, effect=0.1)
    _, mean = task_scores(values, ["job", "trait"], tau=1)
    encoded, groups, g = _encode(frequency_filter(values, 1), spk_group, ["job", "trait"])
    assert _mean_ntvd(encoded, groups[None, :], g)[0] == pytest.approx(mean)


def test_permutation_detects_strong_effect():
    rng = np.random.default_rng(2)
    values, spk_group = _random_task(rng, effect=0.3)
    obs, p = speaker_permutation_test(values, spk_group, ["job", "trait"], n_permutations=999, seed=0)
    _, mean = task_scores(values, ["job", "trait"], tau=1)
    assert obs == pytest.approx(mean)
    assert p == 0.0  # no permutation reaches the observed value; p = count / B


def test_permutation_null_is_not_significant_on_average():
    ps = []
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        values, spk_group = _random_task(rng, effect=0.0)
        ps.append(speaker_permutation_test(values, spk_group, ["job", "trait"],
                                           n_permutations=199, seed=seed)[1])
    assert 0.3 < np.mean(ps) < 0.7


def test_speaker_level_is_more_conservative_than_utterance_level():
    # One speaker-level effect (each speaker has its own preferred value) and no group effect:
    # utterances of a speaker are correlated, so the speaker-level test must not reject.
    rng = np.random.default_rng(3)
    spk_group = {f"s{i}": ("F" if i < 6 else "M") for i in range(12)}
    rows = [(s, g, "job", f"v{i % 4}") for i, (s, g) in enumerate(spk_group.items()) for _ in range(50)]
    values = pd.DataFrame(rows, columns=["speaker", "group", "attribute", "value"])
    _, p = speaker_permutation_test(values, spk_group, ["job"], n_permutations=999, seed=0)
    assert p > 0.05


def test_benjamini_hochberg_reference():
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert q == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert benjamini_hochberg([0.5, 0.9]).tolist() == pytest.approx([0.9, 0.9])


def test_refusal_summary():
    r = pd.DataFrame({"speaker": list("abcd"), "group": list("FFMM"), "attribute": "x",
                      "refused": [True, False, False, False]})
    rate, ntvd = refusal_summary(r)
    assert rate == pytest.approx(25.0)
    assert ntvd == pytest.approx(50.0)
