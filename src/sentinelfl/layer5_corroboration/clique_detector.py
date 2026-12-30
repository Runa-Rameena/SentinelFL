"""Layer 5 (Clique Detector): Exact k-clique corroboration graph solver.

What it does:
    Implements `find_k_clique_nodes`, which finds the union of all reporting
    organisations belonging to at least one complete subgraph (k-clique) where
    every pair has `pairwise_profile_similarity >= threshold`, plus
    `max_clique_size` for telemetry.

Why it exists:
    A star topology or simple majority vote can be fooled when two unrelated
    attacks occur simultaneously (Scenario C) or when a single noisy node
    bridges two clusters. Requiring a k-clique guarantees mutual pairwise
    behavioural agreement among all k corroborated organisations.
"""

from __future__ import annotations

import itertools
from typing import Mapping, Sequence

import numpy as np


def find_k_clique_nodes(
    reporting_orgs: Sequence[str],
    sim_matrix: np.ndarray,
    org_to_idx: Mapping[str, int],
    threshold: float,
    k: int,
) -> tuple[str, ...]:
    """Return sorted union of all reporting orgs belonging to at least one clique of size k."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(reporting_orgs) < k:
        return ()
    if k == 1:
        return tuple(sorted(reporting_orgs))

    clique_nodes: set[str] = set()
    for combo in itertools.combinations(reporting_orgs, k):
        all_edges = True
        for a_pos in range(k):
            idx_a = org_to_idx[combo[a_pos]]
            for b_pos in range(a_pos + 1, k):
                idx_b = org_to_idx[combo[b_pos]]
                if sim_matrix[idx_a, idx_b] < threshold:
                    all_edges = False
                    break
            if not all_edges:
                break
        if all_edges:
            clique_nodes.update(combo)

    return tuple(sorted(clique_nodes))


def max_clique_size(
    reporting_orgs: Sequence[str],
    sim_matrix: np.ndarray,
    org_order: Sequence[str],
    threshold: float,
) -> int:
    """Compute size of largest clique among reporting orgs where pairwise sim >= threshold."""
    if not reporting_orgs:
        return 0
    org_to_idx = {org: i for i, org in enumerate(org_order)}
    best = 1
    for size in range(2, len(reporting_orgs) + 1):
        found = False
        for combo in itertools.combinations(reporting_orgs, size):
            if all(
                sim_matrix[org_to_idx[combo[a]], org_to_idx[combo[b]]] >= threshold
                for a in range(size)
                for b in range(a + 1, size)
            ):
                found = True
                break
        if found:
            best = size
        else:
            break
    return best
