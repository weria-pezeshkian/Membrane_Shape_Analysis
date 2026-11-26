"""Tests for the --Remove-TMD hole-detection helpers in core/fourier_build.py:
- _tmd_threshold: the Nyquist (half-wavelength) threshold formula
- _grid_to_atom_distances: 3D chord distance, periodic in xy, to nearest atom
- _close_enclosed_gaps: periodic-boundary-aware enclosed-region closing
- _assign_tmd_atoms_to_leaflets (exercised only indirectly, through the
  _one_frame tests below - see its own docstring in core/fourier_build.py
  for what it does; core/curvature.py's nearest_surface_intersection/
  surface_normal are the underlying per-leaflet normal-projection primitives)
- _one_frame's dynamic_select path
- _one_frame's remove_tmd selection resolution: bare (True) falls back to
  --center's selection, a string uses that selection directly with no
  --center required
- _build_dynamic_leaflet_reference / _dynamic_leaflet_split: dynamic leaflet
  detection matched against a fixed first-frame reference, independent of
  every other frame
- calc_fourier's progress lines, including the worker's per-step lines
  forwarded to the main process
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np
import pytest

from CALM.calibrate.lambda_calibration import calibrate_lambda
from CALM.core import fourier_build as fb
from CALM.core.fourier_build import (
    _close_enclosed_gaps,
    _grid_to_atom_distances,
    _tmd_threshold,
)
from CALM.core.fourier_core import Fourier_Series_Function, resolve_build_gridsize


class _RecordList(logging.Handler):
    """Keeps every record it handles."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("scattered", [False, True])
@pytest.mark.parametrize("box", [[87.3, 91.9, 120.4, 90.0, 90.0, 90.0], [87.3, 91.9, 120.4, 90.0, 90.0, 60.0]])
def test_wrap_residues_by_cog_matches_mdanalysis_wrap_bit_for_bit(
    seed: int, scattered: bool, box: list[float]
) -> None:
    # scattered: a residue's atoms are spread through the atom order instead
    # of sitting next to each other. The second box is triclinic.
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, size=400)
    resindex = np.repeat(np.arange(len(sizes)), sizes)
    if scattered:
        resindex = rng.permutation(resindex)
    n_atoms = len(resindex)
    # Each residue sits around a random center inside or outside the box, its
    # atoms a few Angstrom apart, so some residues straddle a boundary.
    centers = rng.uniform(-60.0, 150.0, size=(len(sizes), 3))
    positions = (centers[resindex] + rng.normal(0.0, 3.0, size=(n_atoms, 3))).astype(np.float32)

    u = mda.Universe.empty(n_atoms, n_residues=len(sizes), atom_resindex=resindex, trajectory=True)
    u.dimensions = box
    u.atoms.positions = positions
    u.atoms.wrap(compound="residues", center="cog")
    expected = u.atoms.positions.copy()

    u.atoms.positions = positions
    fb._wrap_residues_by_cog(u.atoms)
    assert u.atoms.positions.tobytes() == expected.tobytes()
    assert not np.array_equal(expected, positions)


def test_exclude_solvent_combines_selections_only_when_given() -> None:
    assert fb.exclude_solvent("name PO4", None) == "name PO4"
    assert fb.exclude_solvent("name PO4", "name W NA CL") == "(name PO4) and not (name W NA CL)"


def test_remove_tmd_without_solvent_changes_only_a_selection() -> None:
    assert fb.remove_tmd_without_solvent(False, "name W") is False
    assert fb.remove_tmd_without_solvent(True, "name W") is True
    assert fb.remove_tmd_without_solvent("name BB", "name W") == "(name BB) and not (name W)"
    assert fb.remove_tmd_without_solvent("name BB", None) == "name BB"


def _universe_with_solvent(seed: int) -> mda.Universe:
    """10 'BB' atoms in one residue, 100 two-atom 'PO4'/'C1' residues and 300 one-atom 'W' residues,
    scattered across and beyond a 60 x 60 x 80 box."""
    rng = np.random.default_rng(seed)
    names = ["BB"] * 10 + ["PO4", "C1"] * 100 + ["W"] * 300
    resindex = np.concatenate([np.zeros(10, int), np.repeat(np.arange(1, 101), 2), np.arange(101, 401)])
    u = mda.Universe.empty(len(names), n_residues=401, atom_resindex=resindex, trajectory=True)
    u.add_TopologyAttr("name", names)
    u.dimensions = [60.0, 60.0, 80.0, 90.0, 90.0, 90.0]
    centers = rng.uniform(-20.0, 80.0, size=(401, 3))
    u.atoms.positions = (centers[resindex] + rng.normal(0.0, 2.0, size=(len(names), 3))).astype(np.float32)
    return u


def test_leaflet_index_without_solvent_filters_groups_in_order_and_combines_a_selection() -> None:
    u = _universe_with_solvent(0)
    ndx = {"Upper": [415, 3, 12, 220], "Lower": [11, 300, 14]}
    groups, selection = fb.leaflet_index_without_solvent(u, ndx, None, "name W")
    # Atom numbers are 1-based: 211 and above are W atoms.
    assert groups == {"Upper": [3, 12], "Lower": [11, 14]}
    assert selection is None

    groups, selection = fb.leaflet_index_without_solvent(u, None, "name PO4", "name W")
    assert groups is None
    assert selection == "(name PO4) and not (name W)"

    assert fb.leaflet_index_without_solvent(u, ndx, None, None) == (ndx, None)


@pytest.mark.parametrize("seed", [0, 1])
def test_tracker_with_remove_solvent_moves_the_other_atoms_exactly_as_without_it(seed: int) -> None:
    full = _universe_with_solvent(seed)
    reduced = _universe_with_solvent(seed)
    raw = reduced.atoms.positions.copy()
    solvent = reduced.select_atoms("name W").indices
    kept = reduced.select_atoms("not name W").indices

    fb.Rotation_and_Center_tracker(full, "name BB", None, rotate=True)
    tracker = fb.Rotation_and_Center_tracker(reduced, "name BB", None, rotate=True, remove_solvent="name W")

    assert full.atoms.positions[kept].tobytes() == reduced.atoms.positions[kept].tobytes()
    assert reduced.atoms.positions[solvent].tobytes() == raw[solvent].tobytes()
    assert not np.array_equal(full.atoms.positions[solvent], raw[solvent])
    assert tracker.sel1 == "(name BB) and not (name W)"


def test_tmd_threshold_is_half_the_shortest_wavelength() -> None:
    # Lx/Nx = 300/30 = 10 A (the fit's shortest representable wavelength);
    # Nyquist spacing is half that.
    assert _tmd_threshold(Lx=300.0, Ly=300.0, Nx=30, Ny=30) == 5.0


def test_tmd_threshold_uses_the_finer_of_x_and_y() -> None:
    # x is coarser (Lx/Nx=20 -> half=10), y is finer (Ly/Ny=8 -> half=4):
    # threshold should be the tighter (smaller) of the two half-wavelengths.
    assert _tmd_threshold(Lx=200.0, Ly=80.0, Nx=10, Ny=10) == 4.0


def test_close_enclosed_gaps_fills_an_interior_island() -> None:
    hole = np.zeros((10, 10), dtype=bool)
    hole[2:8, 2:8] = True
    hole[4:6, 4:6] = False  # non-hole island, fully surrounded

    result = _close_enclosed_gaps(hole)
    assert result[4:6, 4:6].all()


def test_close_enclosed_gaps_fills_an_island_touching_the_array_edge() -> None:
    # The island touches (0,0); its periodic neighbor across the wraparound
    # is also hole, so it is enclosed all the way around.
    hole = np.ones((10, 10), dtype=bool)
    hole[0:2, 0:2] = False

    result = _close_enclosed_gaps(hole)
    assert result[0:2, 0:2].all()


def test_close_enclosed_gaps_fills_a_wide_enclosed_island_fully() -> None:
    # A topological fill, not a fixed-radius one: a gap much wider than a
    # couple of grid cells (here 5x5, fully enclosed) still closes
    # completely in one call, with no iterations/size parameter needed at
    # all - unlike the old fixed-radius morphological closing this
    # replaced, where fully closing a gap this wide needed a large enough
    # iteration count, and that same count would over-merge separate holes
    # elsewhere (see the no-merge test below - this is the actual bug fix).
    hole = np.ones((14, 14), dtype=bool)
    hole[4:9, 4:9] = False  # 5x5 non-hole island, fully surrounded

    result = _close_enclosed_gaps(hole)
    assert result[4:9, 4:9].all()


def test_close_enclosed_gaps_never_merges_two_separate_holes_a_few_cells_apart() -> None:
    # Two small hole blobs, open (non-hole) membrane connected all the way
    # around both of them - not enclosing anything between them, so the gap
    # between them must never be filled once it's wider than the single
    # fixed-size (1-iteration) leak-sealing step can bridge (about 2 grid
    # cells - see test_close_enclosed_gaps_seals_a_single_cell_leak below
    # for that intentional, bounded exception). The old far_threshold-
    # derived closing radius (10+ cells for a realistic grid) would bridge
    # blobs this far apart too, over-growing the hole into one blob that
    # doesn't correspond to any real enclosed region - the exact failure
    # mode reported as "the hole is way too large for the protein."
    hole = np.zeros((14, 14), dtype=bool)
    hole[2:5, 2:5] = True
    hole[8:11, 2:5] = True  # 3 empty rows (5-7) separate the two blobs

    result = _close_enclosed_gaps(hole)
    assert not result[5:8, 2:5].any()  # the gap between them stays open
    assert result[2:5, 2:5].all() and result[8:11, 2:5].all()  # the blobs themselves are untouched


def test_close_enclosed_gaps_seals_a_single_cell_leak() -> None:
    # An otherwise fully-enclosing ring of hole with a single-cell gap in
    # its wall still gets its interior filled: without the leak-sealing
    # step, that one gap cell gives the interior a path to the open
    # membrane, so a plain (unsealed) topological fill would leave it
    # empty - reproducing the original un-closed-island bug through a
    # different door. This is real per-grid-point noise territory (e.g. a
    # single lipid atom sitting right at a hole's edge), not a hypothetical.
    hole = np.zeros((14, 14), dtype=bool)
    hole[3:10, 3:10] = True
    hole[4:9, 4:9] = False  # interior, to be filled
    hole[6, 3] = False  # single-cell leak in the ring's left wall

    result = _close_enclosed_gaps(hole)
    assert result[4:9, 4:9].all()


def test_close_enclosed_gaps_bridges_two_holes_exactly_one_cell_apart() -> None:
    # The documented, intentional bound on the leak-sealing step: two hole
    # blobs separated by a single empty row DO merge - the same 1-iteration
    # seal that bridges a single-cell leak in a wall (see the test above)
    # can't tell that apart from two blobs that happen to be exactly that
    # close together. This is the deliberate, resolution-scale (~1 grid
    # cell) trade-off documented in _close_enclosed_gaps's own docstring,
    # not a bug - contrast with the 3-row-gap test above, which stays
    # separate.
    hole = np.zeros((14, 14), dtype=bool)
    hole[2:5, 2:5] = True
    hole[6:9, 2:5] = True  # a single empty row (5) separates the two blobs

    result = _close_enclosed_gaps(hole)
    assert result[5, 2:5].all()


def test_close_enclosed_gaps_leaves_a_periodically_open_strip_alone() -> None:
    # Non-hole columns at both the left and right edges are periodically
    # adjacent, forming one connected strip that reaches outside any single
    # period - not enclosed.
    hole = np.ones((10, 10), dtype=bool)
    hole[:, 0:2] = False
    hole[:, 8:10] = False

    result = _close_enclosed_gaps(hole)
    assert not result[:, 0:2].any()
    assert not result[:, 8:10].any()


def _flat_surface(Lx: float, Ly: float, z: float) -> Fourier_Series_Function:
    f = Fourier_Series_Function(Lx, Ly, 0, 0)  # Nx=Ny=0 -> Anm is just the DC (constant) term
    f.setAnm(np.array([[z]]))
    return f


def _flat_grid(Lx: float, Ly: float, gridsize: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0, Lx, gridsize, endpoint=False)
    y = np.linspace(0, Ly, gridsize, endpoint=False)
    return np.meshgrid(x, y)


def test_one_frame_catches_tmd_gap_at_coarse_lambda_via_spacing_floor(tmp_path: Path) -> None:
    # Nyquist alone (lambda=5nm -> Nx=6 -> half-wavelength 25 A) is too loose
    # to flag a modest 15 A-radius gap; the spacing-based floor (tied to the
    # ~8 A real lipid grid spacing here) is what catches it. Lower leaflet is
    # fully dense (no gap) as a control. Positions are jittered, since a
    # perfectly regular grid has an inherent "half the cells above their own
    # median" pattern from grid geometry alone that a k*median threshold
    # would react to (see test_one_frame_does_not_flag_fully_dense_disordered_leaflet_as_holes
    # for the disordered-but-dense control). A handful of "protein" atoms sit
    # inside the gap, embedded in the membrane (z between the two leaflets),
    # required for the gate (--Remove-TMD requires --center; a hole must be
    # both lipid-unsupported AND spatially plausible as protein-displaced).
    Lx = Ly = Lz = 300.0
    rng = np.random.default_rng(1)
    spacing = 8.0
    xs, ys = np.meshgrid(np.arange(0, Lx, spacing), np.arange(0, Ly, spacing))
    pts = np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0, 1.0, size=(xs.size, 2))
    pts = np.mod(pts, [Lx, Ly])
    center = np.array([Lx / 2, Ly / 2])
    keep = np.linalg.norm(pts - center, axis=1) > 15.0

    upper_xy = pts[keep]  # gap present
    lower_xy = pts  # fully dense, no gap
    protein_xy = center + np.array([[0.0, 0.0], [3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
    protein_z = np.full(len(protein_xy), 50.0)  # between upper (70) and lower (30)

    positions = np.vstack([
        np.column_stack([upper_xy, np.full(len(upper_xy), 70.0)]),
        np.column_stack([lower_xy, np.full(len(lower_xy), 30.0)]),
        np.column_stack([protein_xy, protein_z]),
    ])
    names = ["P"] * (len(upper_xy) + len(lower_xy)) + ["BB"] * len(protein_xy)
    u = mda.Universe.empty(n_atoms=positions.shape[0], trajectory=True)
    u.add_TopologyAttr("name", names)
    u.atoms.positions = positions
    u.dimensions = [Lx, Ly, Lz, 90.0, 90.0, 90.0]

    fb._worker_state["universe"] = u
    fb._worker_state["layer_group"] = u.atoms[: len(upper_xy)]
    fb._worker_state["layer_group_2"] = u.atoms[len(upper_xy):len(upper_xy) + len(lower_xy)]
    fb._worker_state["rotation_and_center"] = SimpleNamespace(
        sel1="name BB", rotate=False, _center=lambda: None
    )
    try:
        result = fb._one_frame(
            0,
            out_dir=str(tmp_path),
            dynamic_select=False,
            until=1,
            Nx=5.0, Ny=5.0,  # lambda_x/lambda_y (nm) -> Nx=Ny=6 for Lx=Ly=300 A
            sqrt_n_atoms=60,
            remove_tmd=True,
            regularize=False,
        )
    finally:
        fb._worker_state.clear()

    hole_mask = np.load(tmp_path / "raw_sft" / "0_hole_mask.npy")
    grid = np.linspace(0, Lx, 60, endpoint=False)
    center_idx = np.argmin(np.abs(grid - Lx / 2))

    assert hole_mask[0, center_idx, center_idx]  # upper: gap correctly flagged

    # Returned hole_stats give calc_fourier something to log; totals must
    # match what actually got saved.
    stats = result["hole_stats"]
    assert stats["n_grid"] == hole_mask[0].size
    assert stats["upper"]["total"] == int(hole_mask[0].sum())
    assert stats["lower"]["total"] == int(hole_mask[1].sum())
    # lower: fully dense at the same xy as upper's gap and protein, so a
    # hole flagged there is a false positive.
    far_from_gap = np.hypot(*(np.meshgrid(grid, grid) - np.array([Lx / 2, Ly / 2])[:, None, None])) > 60
    assert not hole_mask[1][far_from_gap].any()


def test_one_frame_closes_gaps_with_no_iterations_parameter(tmp_path: Path) -> None:
    # _close_enclosed_gaps closes enclosed gaps of any width topologically
    # now (see its own tests), with no iterations/size parameter to derive
    # or pass - _one_frame's remove_tmd block must call it bare.
    Lx = Ly = Lz = 300.0
    rng = np.random.default_rng(1)
    spacing = 8.0
    xs, ys = np.meshgrid(np.arange(0, Lx, spacing), np.arange(0, Ly, spacing))
    pts = np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0, 1.0, size=(xs.size, 2))
    pts = np.mod(pts, [Lx, Ly])
    center = np.array([Lx / 2, Ly / 2])
    keep = np.linalg.norm(pts - center, axis=1) > 15.0

    upper_xy = pts[keep]
    lower_xy = pts
    protein_xy = center + np.array([[0.0, 0.0], [3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
    protein_z = np.full(len(protein_xy), 50.0)

    positions = np.vstack([
        np.column_stack([upper_xy, np.full(len(upper_xy), 70.0)]),
        np.column_stack([lower_xy, np.full(len(lower_xy), 30.0)]),
        np.column_stack([protein_xy, protein_z]),
    ])
    names = ["P"] * (len(upper_xy) + len(lower_xy)) + ["BB"] * len(protein_xy)
    u = mda.Universe.empty(n_atoms=positions.shape[0], trajectory=True)
    u.add_TopologyAttr("name", names)
    u.atoms.positions = positions
    u.dimensions = [Lx, Ly, Lz, 90.0, 90.0, 90.0]

    fb._worker_state["universe"] = u
    fb._worker_state["layer_group"] = u.atoms[: len(upper_xy)]
    fb._worker_state["layer_group_2"] = u.atoms[len(upper_xy):len(upper_xy) + len(lower_xy)]
    fb._worker_state["rotation_and_center"] = SimpleNamespace(
        sel1="name BB", rotate=False, _center=lambda: None
    )
    try:
        with patch.object(fb, "_close_enclosed_gaps", wraps=fb._close_enclosed_gaps) as mock_close:
            fb._one_frame(
                0, out_dir=str(tmp_path), dynamic_select=False, until=1,
                Nx=5.0, Ny=5.0, sqrt_n_atoms=60, remove_tmd=True, regularize=False,
            )
    finally:
        fb._worker_state.clear()

    assert mock_close.call_count == 2  # upper, lower
    assert all(call.kwargs == {} and len(call.args) == 1 for call in mock_close.call_args_list)


def test_one_frame_uses_its_own_tmd_selection_with_no_center_at_all(tmp_path: Path) -> None:
    # --Remove-TMD given its own selection (a string, not True) identifies
    # protein atoms from that selection directly and works with
    # rotation_and_center being None, decoupling the gate from --center -
    # useful for multiple, disconnected transmembrane regions where a
    # single --center selection would be ambiguous to center on.
    Lx = Ly = Lz = 300.0
    rng = np.random.default_rng(1)
    spacing = 8.0
    xs, ys = np.meshgrid(np.arange(0, Lx, spacing), np.arange(0, Ly, spacing))
    pts = np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0, 1.0, size=(xs.size, 2))
    pts = np.mod(pts, [Lx, Ly])
    center = np.array([Lx / 2, Ly / 2])
    keep = np.linalg.norm(pts - center, axis=1) > 15.0

    upper_xy = pts[keep]
    lower_xy = pts
    protein_xy = center + np.array([[0.0, 0.0], [3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
    protein_z = np.full(len(protein_xy), 50.0)

    positions = np.vstack([
        np.column_stack([upper_xy, np.full(len(upper_xy), 70.0)]),
        np.column_stack([lower_xy, np.full(len(lower_xy), 30.0)]),
        np.column_stack([protein_xy, protein_z]),
    ])
    names = ["P"] * (len(upper_xy) + len(lower_xy)) + ["BB"] * len(protein_xy)
    u = mda.Universe.empty(n_atoms=positions.shape[0], trajectory=True)
    u.add_TopologyAttr("name", names)
    u.atoms.positions = positions
    u.dimensions = [Lx, Ly, Lz, 90.0, 90.0, 90.0]

    fb._worker_state["universe"] = u
    fb._worker_state["layer_group"] = u.atoms[: len(upper_xy)]
    fb._worker_state["layer_group_2"] = u.atoms[len(upper_xy):len(upper_xy) + len(lower_xy)]
    fb._worker_state["rotation_and_center"] = None
    try:
        result = fb._one_frame(
            0,
            out_dir=str(tmp_path),
            dynamic_select=False,
            until=1,
            Nx=5.0, Ny=5.0,
            sqrt_n_atoms=60,
            remove_tmd="name BB",
            regularize=False,
        )
    finally:
        fb._worker_state.clear()

    hole_mask = np.load(tmp_path / "raw_sft" / "0_hole_mask.npy")
    grid = np.linspace(0, Lx, 60, endpoint=False)
    center_idx = np.argmin(np.abs(grid - Lx / 2))

    assert hole_mask[0, center_idx, center_idx]  # gap correctly flagged via the separate selection
    stats = result["hole_stats"]
    assert stats["upper"]["total"] == int(hole_mask[0].sum())


def test_one_frame_does_not_flag_fully_dense_disordered_leaflet_as_holes(tmp_path: Path) -> None:
    # A fully dense, disordered (jittered, not perfectly regular) leaflet
    # with no real gap must not be over-flagged: calibrating the spacing
    # threshold against the wrong distance kind (atom-to-atom instead of
    # grid-point-to-nearest-atom) would over-flag normal packing, since
    # grid points can legitimately fall in the gaps between tightly packed
    # atoms even with no hole present.
    Lx = Ly = Lz = 300.0
    rng = np.random.default_rng(0)
    spacing = 8.0
    xs, ys = np.meshgrid(np.arange(0, Lx, spacing), np.arange(0, Ly, spacing))
    pts = np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0, 1.0, size=(xs.size, 2))
    pts = np.mod(pts, [Lx, Ly])

    positions = np.vstack([
        np.column_stack([pts, np.full(len(pts), 70.0)]),
        np.column_stack([pts, np.full(len(pts), 30.0)]),
    ])
    u = mda.Universe.empty(n_atoms=positions.shape[0], trajectory=True)
    u.add_TopologyAttr("name", ["P"] * positions.shape[0])
    u.atoms.positions = positions
    u.dimensions = [Lx, Ly, Lz, 90.0, 90.0, 90.0]

    fb._worker_state["universe"] = u
    fb._worker_state["layer_group"] = u.atoms[: len(pts)]
    fb._worker_state["layer_group_2"] = u.atoms[len(pts):]
    # No protein atoms at all: with no atoms in the universe named "BB",
    # _assign_tmd_atoms_to_leaflets's own selection comes back empty, so
    # this also exercises that an empty selection doesn't crash.
    fb._worker_state["rotation_and_center"] = SimpleNamespace(
        sel1="name BB", rotate=False, _center=lambda: None
    )
    try:
        fb._one_frame(
            0,
            out_dir=str(tmp_path),
            dynamic_select=False,
            until=1,
            Nx=5.0, Ny=5.0,
            sqrt_n_atoms=60,
            remove_tmd=True,
            regularize=False,
        )
    finally:
        fb._worker_state.clear()

    hole_mask = np.load(tmp_path / "raw_sft" / "0_hole_mask.npy")
    # Fully dense, no real gap anywhere: flagged fraction should be small,
    # nowhere close to "almost everything".
    assert hole_mask[0].mean() < 0.05
    assert hole_mask[1].mean() < 0.05


def test_grid_to_atom_distances_respects_periodic_boundary() -> None:
    Lx = Ly = 100.0
    f = _flat_surface(Lx, Ly, 0.0)
    # Single atom right at the corner (0,0). A query point near the OPPOSITE
    # corner (99,99) is close to (0,0) only through periodic wraparound.
    positions = np.array([[0.5, 0.5, 0.0]])

    X = np.array([[99.0]])
    Y = np.array([[99.0]])

    # True (non-periodic) distance from (99,99) to (0.5,0.5) would be ~139 A;
    # periodic distance is ~2.1 A.
    dist = _grid_to_atom_distances(positions, X, Y, f, Lx, Ly)
    assert dist[0, 0] < 5.0


def test_grid_to_atom_distances_grid_point_takes_fitted_surface_height() -> None:
    Lx = Ly = 100.0
    f = _flat_surface(Lx, Ly, 50.0)  # every grid point sits at z=50
    # Atom directly below the query point in xy, at z=0: the only separation
    # is the grid point's own fitted height.
    positions = np.array([[50.0, 50.0, 0.0]])

    X = np.array([[50.0]])
    Y = np.array([[50.0]])

    dist = _grid_to_atom_distances(positions, X, Y, f, Lx, Ly)
    assert np.isclose(dist[0, 0], 50.0)


def test_grid_to_atom_distances_empty_positions_returns_inf() -> None:
    Lx = Ly = 100.0
    f = _flat_surface(Lx, Ly, 0.0)
    X, Y = np.meshgrid([10.0, 20.0], [10.0, 20.0])

    dist = _grid_to_atom_distances(np.empty((0, 3)), X, Y, f, Lx, Ly)
    assert np.all(np.isinf(dist))


# ---- _init_worker: the one real-file-backed entry point other tests bypass ----

def test_init_worker_builds_static_leaflets_from_a_real_ndx_group(tmp_path: Path) -> None:
    # Every other test sets _worker_state directly and never calls
    # _init_worker, so this is the only coverage for its static-ndx branch
    # (assert ndx_groups is not None) - and the only test that round-trips
    # through a real on-disk structure file rather than an in-memory Universe.
    u = mda.Universe.empty(n_atoms=2, trajectory=True)
    u.add_TopologyAttr("name", ["P", "P"])
    u.atoms.positions = [[10.0, 10.0, 70.0], [20.0, 20.0, 30.0]]
    u.dimensions = [100.0, 100.0, 100.0, 90.0, 90.0, 90.0]
    gro_path = tmp_path / "structure.gro"
    u.atoms.write(str(gro_path))

    try:
        fb._init_worker(
            structure=str(gro_path),
            trajectory=str(gro_path),
            ndx_groups={"Upper": [1], "Lower": [2]},  # 1-based, as in a real .ndx file
            dynamic_select=False,
            dynamic_ref=None,
            center=None,
            rotation_direction=None,
            rotate=False,
        )
        layer_group = fb._worker_state["layer_group"]
        layer_group_2 = fb._worker_state["layer_group_2"]
        assert layer_group.positions[0, 2] == 70.0
        assert layer_group_2.positions[0, 2] == 30.0
    finally:
        fb._worker_state.clear()


def test_init_worker_leaves_leaflets_unset_for_dynamic_selection(tmp_path: Path) -> None:
    u = mda.Universe.empty(n_atoms=2, trajectory=True)
    u.add_TopologyAttr("name", ["P", "P"])
    u.atoms.positions = [[10.0, 10.0, 70.0], [20.0, 20.0, 30.0]]
    u.dimensions = [100.0, 100.0, 100.0, 90.0, 90.0, 90.0]
    gro_path = tmp_path / "structure.gro"
    u.atoms.write(str(gro_path))

    ref = fb._DynamicLeafletReference(
        selection="all", first_upper={0}, first_lower={1},
        cutoff=5.0, selection_global_indices=np.arange(2), margin=2.0,
    )
    try:
        fb._init_worker(
            structure=str(gro_path),
            trajectory=str(gro_path),
            ndx_groups=None,
            dynamic_select=True,
            dynamic_ref=ref,
            center=None,
            rotation_direction=None,
            rotate=False,
        )
        assert fb._worker_state["layer_group"] is None
        assert fb._worker_state["layer_group_2"] is None
        assert fb._worker_state["dynamic_ref"] is ref
    finally:
        fb._worker_state.clear()


def test_calc_fourier_runs_end_to_end_with_a_dynamic_selection(tmp_path: Path) -> None:
    # calc_fourier itself has no other test coverage - this exercises its
    # real ProcessPoolExecutor path end to end, including the
    # dynamic-selection branch's assert dynamic_selection is not None.
    xs, ys = np.meshgrid(np.arange(0, 100.0, 10.0), np.arange(0, 100.0, 10.0))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    n = xy.shape[0]
    positions = np.vstack([
        np.column_stack([xy, np.full(n, 70.0)]),
        np.column_stack([xy, np.full(n, 30.0)]),
    ])
    u = mda.Universe.empty(n_atoms=positions.shape[0], trajectory=True)
    u.add_TopologyAttr("name", ["P"] * positions.shape[0])
    u.atoms.positions = positions
    u.dimensions = [100.0, 100.0, 100.0, 90.0, 90.0, 90.0]

    gro_path = tmp_path / "structure.gro"
    u.atoms.write(str(gro_path))
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    args = SimpleNamespace(
        Until=None, index="name P", index_file=None, From=0, Step=1, Workers=1,
        structure=str(gro_path), trajectory=str(gro_path),
        center=None, rotation_direction=None, rotate=False,
        out=str(out_dir), lambda_x=None, lambda_y=None, gridsize=10,
        remove_tmd=False, remove_solvent=None, regularize=False, min_balance=0.6, margin=2.0,
        tmd_proximity_multiple=2.0,
    )

    calm_logger = logging.getLogger("CALM")
    saved = (calm_logger.level, list(calm_logger.handlers), calm_logger.propagate)
    records = _RecordList()
    try:
        calm_logger.handlers = [records]
        calm_logger.setLevel(logging.INFO)
        calm_logger.propagate = False
        fb.calc_fourier(args, mda.Universe(str(gro_path)))
    finally:
        calm_logger.setLevel(saved[0])
        calm_logger.handlers = saved[1]
        calm_logger.propagate = saved[2]

    assert (out_dir / "raw_sft" / "0_A_mn.npy").exists()
    assert (out_dir / "raw_sft" / "0_q_mn.npy").exists()
    assert (out_dir / "raw_sft" / "0_dimensions.npy").exists()

    # The worker's per-step progress lines reach the main process's CALM handlers.
    messages = [record.getMessage() for record in records.records]
    worker_pid = next(record.process for record in records.records if record.getMessage().startswith("frame 0:"))
    assert worker_pid != os.getpid()
    for prefix in (
        "preparation: 1 frames to process",
        "preparation: leaflet reference built from frame 0",
        f"worker {worker_pid}: universe loaded in ",
        f"frame 0: read by worker {worker_pid} in ",
        "frame 0: leaflets split (100 upper, 100 lower atoms) in ",
        "frame 0: surfaces fitted (Nx=",
        "frame 0: written in ",
    ):
        assert any(message.startswith(prefix) for message in messages), prefix


def test_calc_fourier_auto_selects_lambda_when_none_given(tmp_path: Path, caplog: Any) -> None:
    # args.lambda_x/lambda_y both None (nothing given on the command line)
    # must no longer silently fall through to get_fourier_modes' own fixed
    # Nx=Ny=3 default - calc_fourier must call 'CALM calibrate lambda'
    # itself, use its finest-safe recommendation, log it at INFO, and leave
    # args.lambda_x/lambda_y holding the concrete value actually used (so a
    # caller building an SFT - see fourier_sft.py's own build() - can
    # persist it).
    xs, ys = np.meshgrid(np.arange(0, 200.0, 10.0), np.arange(0, 200.0, 10.0))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    n = xy.shape[0]
    positions = np.vstack([
        np.column_stack([xy, np.full(n, 70.0)]),
        np.column_stack([xy, np.full(n, 30.0)]),
    ])
    u = mda.Universe.empty(n_atoms=positions.shape[0], trajectory=True)
    u.add_TopologyAttr("name", ["P"] * positions.shape[0])
    u.atoms.positions = positions
    u.dimensions = [200.0, 200.0, 100.0, 90.0, 90.0, 90.0]

    gro_path = tmp_path / "structure.gro"
    u.atoms.write(str(gro_path))
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    args = SimpleNamespace(
        Until=None, index="name P", index_file=None, From=0, Step=1, Workers=1,
        structure=str(gro_path), trajectory=str(gro_path),
        center=None, rotation_direction=None, rotate=False,
        out=str(out_dir), lambda_x=None, lambda_y=None, gridsize=10,
        remove_tmd=False, remove_solvent=None, regularize=False, min_balance=0.6, margin=2.0,
        tmd_proximity_multiple=2.0,
    )

    # The exact same recommendation calc_fourier's own auto-select must
    # arrive at, computed independently here for a precise (not just
    # "isn't the old fixed 3") assertion below.
    expected_winner, _ = calibrate_lambda(
        args.structure, args.trajectory,
        dynamic_selection=args.index, from_frame=args.From, until_frame=len(u.trajectory), step=args.Step,
    )

    with caplog.at_level(logging.INFO, logger="CALM.core.fourier_build"):
        fb.calc_fourier(args, mda.Universe(str(gro_path)))

    assert "auto-selected lambda_x = lambda_y" in caplog.text
    assert args.lambda_x == pytest.approx(expected_winner.lambda_nm)
    assert args.lambda_y == pytest.approx(expected_winner.lambda_nm)

    A_mn = np.load(out_dir / "raw_sft" / "0_A_mn.npy")
    Nx_used = (A_mn.shape[-2] - 1) // 2
    Ny_used = (A_mn.shape[-1] - 1) // 2
    assert (Nx_used, Ny_used) == (expected_winner.Nx, expected_winner.Ny)
    # A 200x200 A box's own finest-safe recommendation is never the old
    # fixed default - confirms real calibration happened, not a silent
    # no-op that coincidentally reproduced it.
    assert (Nx_used, Ny_used) != (3, 3)


def _write_square_leaflet_structure(path: Path, box: float = 200.0, spacing: float = 10.0) -> mda.Universe:
    xs, ys = np.meshgrid(np.arange(0, box, spacing), np.arange(0, box, spacing))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    n = xy.shape[0]
    positions = np.vstack([
        np.column_stack([xy, np.full(n, 70.0)]),
        np.column_stack([xy, np.full(n, 30.0)]),
    ])
    u = mda.Universe.empty(n_atoms=positions.shape[0], trajectory=True)
    u.add_TopologyAttr("name", ["P"] * positions.shape[0])
    u.atoms.positions = positions
    u.dimensions = [box, box, 100.0, 90.0, 90.0, 90.0]
    u.atoms.write(str(path))
    return u


def test_calc_fourier_raises_gridsize_when_not_given_to_avoid_aliasing(tmp_path: Path) -> None:
    # args.gridsize=None (not given) alongside auto-selected lambda on a
    # 200x200 A box - whatever Nx the auto-selected lambda implies, the
    # resulting A_mn's own raw_sft output must have been evaluated (for
    # --Remove-TMD/hole-mask purposes) on a grid fine enough not to alias
    # it: gridsize must land at resolve_build_gridsize's own value, not the
    # untouched DEFAULT_GRIDSIZE=100 fallback that ignored Nx entirely.
    gro_path = tmp_path / "structure.gro"
    _write_square_leaflet_structure(gro_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    args = SimpleNamespace(
        Until=None, index="name P", index_file=None, From=0, Step=1, Workers=1,
        structure=str(gro_path), trajectory=str(gro_path),
        center=None, rotation_direction=None, rotate=False,
        out=str(out_dir), lambda_x=None, lambda_y=None, gridsize=None,
        remove_tmd=False, remove_solvent=None, regularize=False, min_balance=0.6, margin=2.0,
        tmd_proximity_multiple=2.0,
    )

    fb.calc_fourier(args, mda.Universe(str(gro_path)))

    A_mn = np.load(out_dir / "raw_sft" / "0_A_mn.npy")
    Nx_used = (A_mn.shape[-2] - 1) // 2
    Ny_used = (A_mn.shape[-1] - 1) // 2
    assert args.gridsize == resolve_build_gridsize(None, Nx_used, Ny_used)
    assert args.gridsize >= 2 * max(Nx_used, Ny_used)


def test_calc_fourier_leaves_an_explicitly_given_gridsize_untouched(tmp_path: Path) -> None:
    # An explicit --gridsize is never second-guessed or raised, even when
    # it's below the Nyquist minimum for the (here, auto-selected) lambda -
    # only "not given" gets a computed default.
    gro_path = tmp_path / "structure.gro"
    _write_square_leaflet_structure(gro_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    args = SimpleNamespace(
        Until=None, index="name P", index_file=None, From=0, Step=1, Workers=1,
        structure=str(gro_path), trajectory=str(gro_path),
        center=None, rotation_direction=None, rotate=False,
        out=str(out_dir), lambda_x=None, lambda_y=None, gridsize=10,
        remove_tmd=False, remove_solvent=None, regularize=False, min_balance=0.6, margin=2.0,
        tmd_proximity_multiple=2.0,
    )

    fb.calc_fourier(args, mda.Universe(str(gro_path)))

    assert args.gridsize == 10


# ---- _one_frame's dynamic_select path ----

def _two_leaflet_universe(
    Lx: float = 100.0, Ly: float = 100.0, Lz: float = 100.0,
    upper_z: float = 70.0, lower_z: float = 30.0, spacing: float = 10.0,
) -> tuple[mda.Universe, int]:
    xs, ys = np.meshgrid(np.arange(0, Lx, spacing), np.arange(0, Ly, spacing))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    n = xy.shape[0]
    positions = np.vstack([
        np.column_stack([xy, np.full(n, upper_z)]),
        np.column_stack([xy, np.full(n, lower_z)]),
    ])
    u = mda.Universe.empty(n_atoms=positions.shape[0], trajectory=True)
    u.add_TopologyAttr("name", ["P"] * positions.shape[0])
    u.atoms.positions = positions
    u.dimensions = [Lx, Ly, Lz, 90.0, 90.0, 90.0]
    return u, n


def test_one_frame_dynamic_select_runs_without_error(tmp_path: Path) -> None:
    # Exercises _one_frame's use of _dynamic_leaflet_groups against a fixed
    # _worker_state["dynamic_ref"] - the same reference every frame in a
    # real run is matched against, with no dependency on any other frame.
    universe, n_per_leaflet = _two_leaflet_universe()
    dimensions = np.array(universe.dimensions, dtype=np.float64)
    first_upper, first_lower, cutoff = fb._bootstrap_dynamic_leaflet_split(
        universe.atoms.positions, dimensions, min_balance=0.6, margin=2.0
    )

    fb._worker_state["universe"] = universe
    fb._worker_state["layer_group"] = None
    fb._worker_state["layer_group_2"] = None
    fb._worker_state["rotation_and_center"] = None
    fb._worker_state["dynamic_ref"] = fb._DynamicLeafletReference(
        selection="all",
        first_upper=first_upper,
        first_lower=first_lower,
        cutoff=cutoff,
        selection_global_indices=np.arange(2 * n_per_leaflet),
        margin=2.0,
    )
    try:
        fb._one_frame(
            0,
            out_dir=str(tmp_path),
            dynamic_select=True,
            until=1,
            Nx=8.0, Ny=8.0,  # lambda_x/lambda_y (nm) -> Nx=Ny=1 for Lx=Ly=100 A
            sqrt_n_atoms=10,
            remove_tmd=False,
            regularize=False,
        )
    finally:
        fb._worker_state.clear()

    raw_dir = tmp_path / "raw_sft"
    assert (raw_dir / "0_A_mn.npy").exists()
    assert (raw_dir / "0_q_mn.npy").exists()
    A_mn = np.load(raw_dir / "0_A_mn.npy")
    assert A_mn.shape[0] == 3  # upper, lower, middle


# ---- dynamic leaflet detection matched against a fixed reference ----

def test_build_dynamic_leaflet_reference_clusters_the_first_frame() -> None:
    universe, n_per_leaflet = _two_leaflet_universe()
    ref = fb._build_dynamic_leaflet_reference(universe, 0, "all", min_balance=0.6, margin=2.0)

    assert ref.selection == "all"
    assert len(ref.first_upper) == n_per_leaflet
    assert len(ref.first_lower) == n_per_leaflet
    assert set(ref.first_upper).isdisjoint(ref.first_lower)
    np.testing.assert_array_equal(ref.selection_global_indices, np.arange(2 * n_per_leaflet))


def test_dynamic_leaflet_split_reassigns_a_flip_flopped_atom_against_a_fixed_reference() -> None:
    # Frame 0 (the fixed reference): two 3x3 grids (spacing 1 A,
    # densely/redundantly connected so no single atom is load-bearing for
    # its own group's connectivity), one at z=70 (upper, atoms 0-8), one at
    # z=30 (lower, atoms 9-17).
    # Frame 1: atom 0 (an upper corner) moves down to join the lower grid -
    # a flip-flop. Its own split, matched against the frame-0 reference
    # (not against any intermediate frame), must still move it to lower
    # without disturbing anyone else's assignment.
    grid = np.array([[i, j] for i in range(3) for j in range(3)], dtype=float)
    upper_xy = grid + [50.0, 50.0]
    lower_xy = grid + [50.0, 50.0]

    frame0_positions = np.vstack([
        np.column_stack([upper_xy, np.full(9, 70.0)]),
        np.column_stack([lower_xy, np.full(9, 30.0)]),
    ])

    frame1_positions = frame0_positions.copy()
    frame1_positions[0] = [lower_xy[0, 0], lower_xy[0, 1], 30.0]  # atom 0 flip-flops to lower

    dimensions = np.array([100.0, 100.0, 100.0, 90.0, 90.0, 90.0])

    ref_upper, ref_lower, cutoff = fb._bootstrap_dynamic_leaflet_split(
        frame0_positions, dimensions, min_balance=0.6, margin=2.0
    )
    assert sorted(ref_upper) == list(range(9))
    assert sorted(ref_lower) == list(range(9, 18))

    upper1, lower1 = fb._dynamic_leaflet_split(
        frame1_positions, dimensions, ref_upper, ref_lower, cutoff, margin=2.0
    )
    assert sorted(upper1) == list(range(1, 9))  # atom 0 dropped out
    assert sorted(lower1) == [0] + list(range(9, 18))  # and rejoined the other leaflet
