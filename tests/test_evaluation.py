from pathlib import Path

import pytest

from utils.evaluation import (
    evaluate_scores,
    operating_threshold,
    rank_failures,
    roc_curve,
    ScoredTestImage,
)


def test_operating_threshold_uses_conservative_holdout_ties() -> None:
    threshold, holdoutFpr = operating_threshold([3, 3, 3, 1, 1, 1, 1, 1], 0.25)
    assert threshold == 3
    assert holdoutFpr == 0

    threshold, holdoutFpr = operating_threshold([1, 1, 1, 1], 0.25)
    assert threshold == 1
    assert holdoutFpr == 0


def test_evaluation_counts_and_uncertainty() -> None:
    result = evaluate_scores(
        [0.9, 0.8, 0.4, 0.3, 0.2, 0.1],
        [False, False, False, True, True, True],
        0.5,
    )
    assert result.falsePositives == 2
    assert result.falseNegatives == 3
    assert result.truePositives == 0
    assert result.trueNegatives == 1
    assert result.fpr.successes == 2
    assert result.fpr.total == 3
    assert result.fnr.successes == 3
    assert result.fnr.total == 3
    assert 0 <= result.fpr.lower <= result.fpr.rate <= result.fpr.upper <= 1
    assert 0 <= result.fnr.lower <= result.fnr.rate <= result.fnr.upper <= 1


def test_inclusive_and_strict_decisions_differ_at_ties() -> None:
    strict = evaluate_scores([1, 1, 0], [True, False, False], 1)
    inclusive = evaluate_scores([1, 1, 0], [True, False, False], 1, decision="inclusive")
    assert strict.falsePositives == 0
    assert strict.truePositives == 0
    assert inclusive.falsePositives == 1
    assert inclusive.truePositives == 1


def test_roc_curve_is_perfect_for_separated_scores() -> None:
    result = roc_curve([0.1, 0.2, 0.8, 0.9], [False, False, True, True])
    assert result.auc == pytest.approx(1.0)
    assert result.points[0].fpr == 0
    assert result.points[0].tpr == 0
    assert result.points[-1].fpr == 1
    assert result.points[-1].tpr == 1


def test_rank_failures_returns_worst_fp_and_fn() -> None:
    records = [
        ScoredTestImage(Path("good-a"), "good", False, 0.9, True, None),
        ScoredTestImage(Path("good-b"), "good", False, 0.4, False, None),
        ScoredTestImage(Path("bad-a"), "scratch", True, 0.8, True, None),
        ScoredTestImage(Path("bad-b"), "bent", True, 0.2, False, None),
    ]
    falsePositives, falseNegatives = rank_failures(records, threshold=0.5, count=3)
    assert [str(record.path) for record in falsePositives] == ["good-a"]
    assert [str(record.path) for record in falseNegatives] == ["bad-b"]


@pytest.mark.parametrize(
    ("scores", "labels"),
    [([], []), ([1], []), ([float("inf")], [True])],
)
def test_invalid_evaluation_inputs(scores, labels) -> None:
    if not scores:
        with pytest.raises(ValueError):
            evaluate_scores(scores, labels, 0.5)
    elif len(scores) != len(labels):
        with pytest.raises(ValueError):
            evaluate_scores(scores, labels, 0.5)
    else:
        with pytest.raises(ValueError):
            evaluate_scores(scores, labels, 0.5)
