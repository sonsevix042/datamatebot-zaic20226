"""Canonical majority voting, calibrated abstention and Adaptive Voting policy (+1 / 0 / -1 scoring)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from ..benchmark.metrics import canonicalize_for_voting


def vote_candidates(
    candidates: List[Dict[str, Any]],
    min_agreement: int = 3,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Aggregate candidate prediction dicts using canonicalized majority voting.

    Returns (chosen_record, metadata). If no canonical group reaches `min_agreement`,
    returns `{"type": "abstain"}` to avoid a -1 penalty.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    valid_total = 0

    for cand in candidates:
        key = canonicalize_for_voting(cand)
        if key is None:
            continue
        grouped[key].append(cand)
        valid_total += 1

    if not grouped:
        return {"type": "abstain"}, {"votes": 0, "valid_total": 0, "agreement_ratio": 0.0}

    counts = Counter({k: len(v) for k, v in grouped.items()})
    best_key, best_votes = counts.most_common(1)[0]

    top_items = counts.most_common(2)
    is_tie = len(top_items) > 1 and top_items[0][1] == top_items[1][1]

    meta = {
        "votes": best_votes,
        "valid_total": valid_total,
        "agreement_ratio": round(best_votes / max(1, len(candidates)), 4),
        "is_tie": is_tie,
    }

    if best_votes >= min_agreement and not is_tie:
        return grouped[best_key][0], meta

    return {"type": "abstain"}, meta


@dataclass
class AdaptiveVotingConfig:
    """Adaptive Voting: n=1 by default (fast chat), n=3 on repair / 'Kiểm chứng kỹ', n=5 for Benchmark Mode."""

    default_n: int = 1
    escalated_n: int = 3
    benchmark_n: int = 5
    min_agreement_n3: int = 2
    min_agreement_n5: int = 3
    escalate_on_repair: bool = True


def decide_voting_plan(
    mode: str,
    thorough: bool = False,
    needed_repair: bool = False,
    config: AdaptiveVotingConfig | None = None,
) -> Tuple[int, int]:
    """Return `(n_samples, min_agreement)` for a mode ('benchmark' | 'chatbot')."""
    cfg = config or AdaptiveVotingConfig()
    if mode == "benchmark":
        return cfg.benchmark_n, cfg.min_agreement_n5
    if thorough or (needed_repair and cfg.escalate_on_repair):
        return cfg.escalated_n, cfg.min_agreement_n3
    return cfg.default_n, 1
