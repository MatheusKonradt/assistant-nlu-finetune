"""Scores of the span and split predictions (used by the bench and the data tests)."""

from nlu.joint.labels import SLOTS
from nlu.shared.words import Span


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "n": tp + fn}


def score(gold: list[list[Span]], pred: list[list[Span]]) -> dict:
    """Exact span match (type and both edges). Also the share of sentences with every slot right."""
    total = [0, 0, 0]
    per = {k: [0, 0, 0] for k in SLOTS}
    exact = 0
    for g, p in zip(gold, pred):
        gs, ps = set(g), set(p)
        exact += gs == ps
        for kind in SLOTS:
            gk = {x for x in gs if x[0] == kind}
            pk = {x for x in ps if x[0] == kind}
            for acc in (per[kind], total):
                acc[0] += len(gk & pk)
                acc[1] += len(pk - gk)
                acc[2] += len(gk - pk)
    return {
        "all": _prf(*total),
        "by_type": {k: _prf(*v) for k, v in per.items()},
        "sentences": len(gold),
        "sentence_exact": exact / len(gold) if gold else 0.0,
    }


def split_score(gold: list[list[int]], pred: list[list[int]]) -> dict:
    """gold and pred: the start chars of each sentence. `exact`: all starts right. `multi`: found two or more commands."""
    exact = sum(sorted(g) == sorted(p) for g, p in zip(gold, pred))
    tp = sum(len(g) >= 2 and len(p) >= 2 for g, p in zip(gold, pred))
    fp = sum(len(g) < 2 and len(p) >= 2 for g, p in zip(gold, pred))
    fn = sum(len(g) >= 2 and len(p) < 2 for g, p in zip(gold, pred))
    return {"exact": exact / len(gold), "multi_precision": tp / (tp + fp) if tp + fp else 1.0,
            "multi_recall": tp / (tp + fn) if tp + fn else 1.0, "n": len(gold)}
