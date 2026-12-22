"""Backward-compatible shim: use `datamate.core.voting`."""

from .core.voting import (  # noqa: F401
    AdaptiveVotingConfig,
    decide_voting_plan,
    vote_candidates,
)
