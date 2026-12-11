"""Pure metric functions for the eval report. No database, no LLM: easy to test.

Terms used in the report:
- precision of a problem type: of the invoices we flagged with it, how many really had it.
- recall of a problem type: of the invoices that really had it, how many we flagged.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile (p50, p95). None for no data."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True)
class TypeScore:
    type: str
    true_positive: int
    false_positive: int
    false_negative: int

    @property
    def precision(self) -> float | None:
        flagged = self.true_positive + self.false_positive
        return None if flagged == 0 else self.true_positive / flagged

    @property
    def recall(self) -> float | None:
        real = self.true_positive + self.false_negative
        return None if real == 0 else self.true_positive / real


def exception_scores(rows: Iterable[tuple[Iterable[str], Iterable[str]]]) -> list[TypeScore]:
    """rows: (expected types, found types) per invoice. Counted once per invoice per type, so a
    problem repeated on two lines is still one problem on that invoice."""
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    for expected, found in rows:
        want, got = set(expected), set(found)
        tp.update(want & got)
        fp.update(got - want)
        fn.update(want - got)
    return [TypeScore(t, tp[t], fp[t], fn[t]) for t in sorted(set(tp) | set(fp) | set(fn))]


@dataclass(frozen=True)
class QueueScore:
    total: int
    correct: int  # landed in the queue the answer key says
    dangerous: int  # should have been stopped (exception) but reached the approval queue
    over_flagged: int  # clean, but sent to the exception queue

    @property
    def accuracy(self) -> float | None:
        return None if self.total == 0 else self.correct / self.total


def queue_score(rows: Iterable[tuple[str, str]]) -> QueueScore:
    """rows: (expected queue, actual queue), each 'approval' or 'exception'."""
    total = correct = dangerous = over = 0
    for expected, actual in rows:
        total += 1
        if expected == actual:
            correct += 1
        elif expected == "exception" and actual == "approval":
            dangerous += 1
        elif expected == "approval" and actual == "exception":
            over += 1
    return QueueScore(total, correct, dangerous, over)


def citation_stats(findings: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Over all contract findings: how many cited a clause, how many of those citations were real
    (one of the retrieved clauses), and how many unverified answers reached a reviewer as if they
    were a firm yes/no (must be 0: an unverified citation is downgraded to 'unclear')."""
    cited = verified = firm_unverified = findings_total = 0
    for f in findings:
        findings_total += 1
        if f.get("model_clause_ref"):
            cited += 1
            if f.get("citation_verified"):
                verified += 1
        if f.get("allowed") in ("yes", "no") and not f.get("citation_verified"):
            firm_unverified += 1
    return {
        "findings": findings_total,
        "cited": cited,
        "verified": verified,
        "firm_but_unverified": firm_unverified,
    }


def field_accuracy(rows: Iterable[dict[str, bool | None]]) -> dict[str, tuple[int, int]]:
    """rows: {field: matched?} per document, None when the answer key doesn't give that field.
    Returns {field: (correct, scored)}."""
    correct: Counter[str] = Counter()
    scored: Counter[str] = Counter()
    for row in rows:
        for name, matched in row.items():
            if matched is None:
                continue
            scored[name] += 1
            correct[name] += bool(matched)
    return {name: (correct[name], scored[name]) for name in scored}


def by_source(
    rows: Iterable[dict[str, Any]], key: str = "common"
) -> dict[str, dict[str, tuple[int, int]]]:
    grouped: dict[str, list[dict[str, bool | None]]] = defaultdict(list)
    for row in rows:
        grouped[row["source"]].append(row[key])
    return {source: field_accuracy(items) for source, items in grouped.items()}


def pct(correct: int, total: int) -> str:
    return "n/a" if total == 0 else f"{100 * correct / total:.1f}% ({correct}/{total})"


def ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"
