from __future__ import annotations

import numpy as np
from MDAnalysis.lib.distances import distance_array
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _split_score(sizes: list[int], total: int, min_balance: float) -> float:
    """Score a candidate 2-leaflet split.

    Score is the fraction of `total` covered by the two largest components,
    or -1.0 if there are fewer than 2 components or their size balance
    (1.0 = equal sizes, 0.0 = one is empty) is below `min_balance`.
    """
    if len(sizes) < 2:
        return -1.0
    n0, n1 = sizes[0], sizes[1]
    balance = 1.0 - abs(n0 - n1) / (n0 + n1)
    if balance < min_balance:
        return -1.0
    return (n0 + n1) / total


def _minimum_spanning_edges(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimum spanning forest of a dense symmetric distance matrix, built with Prim's algorithm.

    Returns (source, target, weight) arrays, one entry per forest edge.
    Zero entries count as non-edges. Memory use is O(N) on top of `matrix`.
    """
    n = matrix.shape[0]
    remaining = np.arange(1, n)
    nearest = np.full(n - 1, np.inf)
    parent = np.full(n - 1, -1)
    source: list[int] = []
    target: list[int] = []
    weight: list[float] = []
    current = 0
    while remaining.size:
        row = matrix[current, remaining]
        closer = (row > 0) & (row < nearest)
        nearest[closer] = row[closer]
        parent[closer] = current
        k = int(np.argmin(nearest))
        # parent -1 means no positive-distance edge reaches the tree, so this atom starts a new tree.
        if parent[k] >= 0:
            source.append(int(parent[k]))
            target.append(int(remaining[k]))
            weight.append(float(nearest[k]))
        current = int(remaining[k])
        # Moves the last entry into slot k and shrinks all three arrays by one.
        last = remaining.size - 1
        remaining[k], nearest[k], parent[k] = remaining[last], nearest[last], parent[last]
        remaining, nearest, parent = remaining[:last], nearest[:last], parent[:last]
    return np.array(source, dtype=int), np.array(target, dtype=int), np.array(weight, dtype=float)


def get_components(
    matrix: np.ndarray,
    low_percentile: float = 0.01,
    high_percentile: float = 50.0,
    n_steps: int = 40,
    min_balance: float = 0.6,
) -> tuple[list[set[int]], float]:
    """Find the best 2-leaflet split of a periodic pairwise distance matrix.

    Scans distance-percentile cutoffs (log-spaced, `n_steps` steps from
    `low_percentile` to `high_percentile`); at each cutoff, atoms within
    that distance of each other are connected, and the resulting connected
    components are a candidate split, scored by `_split_score`. Returns the
    two largest components of the best-scoring cutoff and that cutoff's
    actual distance value.

    The components at each cutoff are those of the minimum spanning forest
    restricted to edges at or below the cutoff, which equal the components
    of the full within-cutoff graph. The scan stops at the first cutoff
    with at most two components.

    Raises ValueError if no cutoff yields a split meeting `min_balance`.

    `min_balance=0.6` accepts splits down to about 7:3 - an empirical
    choice, looser than the one directly comparable precedent found in
    the wider literature (MDAnalysis's own `LeafletFinder.optimize_cutoff`,
    `max_imbalance=0.2`, i.e. ~6:4), chosen deliberately to tolerate real
    protein-induced leaflet-size asymmetry across many trajectory frames
    rather than a single offline cutoff optimization.
    """
    total = matrix.shape[0]
    cutoffs = np.percentile(matrix, np.geomspace(low_percentile, high_percentile, n_steps))
    source, target, weight = _minimum_spanning_edges(matrix)
    best_score = -1.0
    best_labels: np.ndarray | None = None
    best_order: np.ndarray | None = None
    best_cutoff: float | None = None

    for dist_cutoff in cutoffs:
        keep = weight <= dist_cutoff
        forest = coo_matrix((np.ones(int(keep.sum())), (source[keep], target[keep])), shape=(total, total))
        n_components, labels = connected_components(forest, directed=False)
        sizes = np.bincount(labels, minlength=n_components)
        # Labels are numbered by each component's lowest atom index, so the stable sort breaks size ties by that index.
        order = np.argsort(-sizes, kind="stable")
        score = _split_score(sizes[order].tolist(), total, min_balance)
        if score > best_score:
            best_score = score
            best_labels = labels
            best_order = order
            best_cutoff = float(dist_cutoff)
        # Components only merge as the cutoff grows, so from here on every cutoff scores the same or -1.
        if n_components <= 2:
            break

    if best_labels is None or best_order is None or best_cutoff is None:
        raise ValueError(
            "Could not find a 2-component split of the selection meeting "
            f"min_balance={min_balance} across percentiles "
            f"{low_percentile}-{high_percentile}."
        )
    best_components = [set(np.flatnonzero(best_labels == label).tolist()) for label in best_order[:2]]
    return best_components, best_cutoff


def _still_connected(group: set[int], positions: np.ndarray, box: np.ndarray, cutoff: float) -> set[int]:
    """Subset of `group` (local indices) still within `cutoff` of another member of `group`."""
    idx = sorted(group)
    if len(idx) < 2:
        return set()
    d = distance_array(positions[idx], positions[idx], box=box)
    np.fill_diagonal(d, np.inf)
    min_other = d.min(axis=1)
    return {i for i, keep in zip(idx, min_other <= cutoff, strict=True) if keep}


def _min_dist_to(group: set[int], cand_pos: np.ndarray, positions: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Per-row minimum distance from `cand_pos` to the members of `group` (local indices into `positions`)."""
    if not group:
        return np.full(len(cand_pos), np.inf)
    d = distance_array(cand_pos, positions[sorted(group)], box=box)
    return d.min(axis=1)


def track_components(
    positions: np.ndarray,
    box: np.ndarray,
    prev_upper: set[int],
    prev_lower: set[int],
    cutoff: float,
) -> tuple[set[int], set[int]]:
    """Update a previous (upper, lower) leaflet assignment for the current frame.

    `positions`, `prev_upper`, `prev_lower`, and the return value all use
    local indices into `positions`. Uses the persisted `cutoff` distance
    (from `get_components`) for both passes:

    - an atom is dropped from its group if no longer within `cutoff` of any
      other atom currently in that group;
    - an unassigned atom joins a group if it is within `cutoff` of exactly
      one group; within `cutoff` of both or neither leaves it unassigned.
    """
    positions = np.asarray(positions)
    n = len(positions)

    upper = _still_connected(prev_upper, positions, box, cutoff)
    lower = _still_connected(prev_lower, positions, box, cutoff)

    unassigned = sorted(set(range(n)) - upper - lower)
    if unassigned and (upper or lower):
        cand_pos = positions[unassigned]

        close_upper = _min_dist_to(upper, cand_pos, positions, box) <= cutoff
        close_lower = _min_dist_to(lower, cand_pos, positions, box) <= cutoff

        for i, cu, cl in zip(unassigned, close_upper, close_lower, strict=True):
            if cu and not cl:
                upper.add(i)
            elif cl and not cu:
                lower.add(i)

    return upper, lower


def _own_nearest(idx: np.ndarray, positions: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Per-atom nearest-neighbor distance within `positions[idx]` itself (local indices)."""
    if len(idx) < 2:
        return np.full(len(idx), np.inf)
    d = distance_array(positions[idx], positions[idx], box=box)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def apply_margin_filter(
    positions: np.ndarray,
    box: np.ndarray,
    upper: set[int],
    lower: set[int],
    margin: float = 2.0,
) -> tuple[set[int], set[int]]:
    """Drop atoms that aren't decisively closer to one leaflet than the other.

    An atom is dropped from upper/lower if its distance to the nearest atom
    in the OTHER leaflet is less than `margin` times its distance to the
    nearest atom in its OWN leaflet. `positions`, `upper`, `lower`, and the
    return value use local indices.

    XY-connectivity alone (`get_components`/`track_components`) can miss an
    atom that is well-connected sideways to its own leaflet but squeezed
    toward the mid-plane (e.g. near a protein, or mid flip-flop); this
    checks the inter-leaflet distance directly instead, which genuine
    membrane curvature preserves but a structural anomaly does not.
    """
    positions = np.asarray(positions)
    upper_idx = np.array(sorted(upper), dtype=int)
    lower_idx = np.array(sorted(lower), dtype=int)

    own_upper = _own_nearest(upper_idx, positions, box)
    own_lower = _own_nearest(lower_idx, positions, box)

    if len(upper_idx) and len(lower_idx):
        cross = distance_array(positions[upper_idx], positions[lower_idx], box=box)
        other_for_upper = cross.min(axis=1)
        other_for_lower = cross.min(axis=0)
    else:
        other_for_upper = np.full(len(upper_idx), np.inf)
        other_for_lower = np.full(len(lower_idx), np.inf)

    keep_upper = {
        i for i, own, other in zip(upper_idx, own_upper, other_for_upper, strict=True) if other >= margin * own
    }
    keep_lower = {
        i for i, own, other in zip(lower_idx, own_lower, other_for_lower, strict=True) if other >= margin * own
    }

    return keep_upper, keep_lower


def _label_by_z(
    component_a: set[int],
    component_b: set[int],
    positions: np.ndarray,
) -> tuple[set[int], set[int]]:
    """Return (component_a, component_b) reordered as (upper, lower) by mean z.

    Indices are local into `positions`.
    """
    z_a = np.mean(positions[sorted(component_a), 2])
    z_b = np.mean(positions[sorted(component_b), 2])
    return (component_a, component_b) if z_a > z_b else (component_b, component_a)


if __name__ == "__main__":
    pass
