from evals.metrics import (
    by_source,
    citation_stats,
    exception_scores,
    field_accuracy,
    pct,
    percentile,
    queue_score,
)


def test_percentiles_use_nearest_rank() -> None:
    values = list(range(1, 101))
    assert (percentile(values, 50), percentile(values, 95)) == (50, 95)
    assert percentile([7], 95) == 7 and percentile([], 50) is None


def test_precision_and_recall_per_type() -> None:
    scores = {
        s.type: s
        for s in exception_scores(
            [
                (["price_above_po"], ["price_above_po"]),  # caught
                (["price_above_po"], []),  # missed
                ([], ["price_above_po"]),  # false alarm
                (["duplicate_invoice"], ["duplicate_invoice", "duplicate_invoice"]),  # repeat = 1
            ]
        )
    }
    price = scores["price_above_po"]
    assert (price.true_positive, price.false_positive, price.false_negative) == (1, 1, 1)
    assert price.precision == 0.5 and price.recall == 0.5
    assert scores["duplicate_invoice"].precision == 1.0


def test_a_type_never_flagged_has_no_precision() -> None:
    (score,) = exception_scores([(["missing_po"], [])])
    assert score.precision is None and score.recall == 0.0


def test_queue_score_separates_dangerous_from_over_flagged() -> None:
    score = queue_score(
        [
            ("approval", "approval"),
            ("exception", "exception"),
            ("exception", "approval"),  # dangerous
            ("approval", "exception"),  # over-flagged
        ]
    )
    assert (score.total, score.correct, score.dangerous, score.over_flagged) == (4, 2, 1, 1)
    assert score.accuracy == 0.5


def test_citation_stats_counts_unverified_firm_answers() -> None:
    stats = citation_stats(
        [
            {"model_clause_ref": "4.2", "citation_verified": True, "allowed": "yes"},
            {
                "model_clause_ref": "9.9",
                "citation_verified": False,
                "allowed": "unclear",
            },  # downgraded
            {"model_clause_ref": None, "citation_verified": False, "allowed": "unclear"},
            {"model_clause_ref": "1.1", "citation_verified": False, "allowed": "no"},  # bad
        ]
    )
    assert stats == {"findings": 4, "cited": 3, "verified": 1, "firm_but_unverified": 1}


def test_field_accuracy_skips_fields_the_key_does_not_give() -> None:
    result = field_accuracy([{"total": True, "date": None}, {"total": False, "date": True}])
    assert result == {"total": (1, 2), "date": (1, 1)}


def test_by_source_groups_rows() -> None:
    rows = [
        {"source": "A", "common": {"total": True}},
        {"source": "B", "common": {"total": False}},
        {"source": "A", "common": {"total": False}},
    ]
    assert by_source(rows) == {"A": {"total": (1, 2)}, "B": {"total": (0, 1)}}


def test_pct_formatting() -> None:
    assert pct(1, 4) == "25.0% (1/4)" and pct(0, 0) == "n/a"
