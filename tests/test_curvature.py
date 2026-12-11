"""Tests for shape_operator_curvatures, f/_thickness_root (the per-point
brentq root search for a ray-surface intersection along a local normal),
brentq_per_point/thickness_roots, and analyze/analyze.py's bilayer
thickness, checked against the exact thickness of sinusoidal bilayers
whose normal rays cross the periodic box edges.
"""

from __future__ import annotations

import argparse
from functools import partial

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

from CALM.analyze.analyze import analysis, circle_cutter
from CALM.core.curvature import (
    _thickness_root,
    brentq_per_point,
    nearest_surface_intersection,
    shape_operator_curvatures,
    surface_normal,
    thickness_roots,
)
from CALM.core.fourier_core import Fourier_Phasor_Evaluator, Fourier_Series_Function
from CALM.core.fourier_sft import SFT
from CALM.core.rotation import rotated_grid


def make_surface(
    Nx: int = 2, Ny: int = 2, Lx: float = 100.0, Ly: float = 80.0, seed: int = 3
) -> Fourier_Series_Function:
    rng = np.random.default_rng(seed)
    f = Fourier_Series_Function(Lx, Ly, Nx, Ny)
    f.setAnm(rng.uniform(-1.0, 1.0, size=f.Anm.shape))
    return f


def test_shape_operator_curvature_self_consistency() -> None:
    f = make_surface()
    x = np.linspace(10, f.Lx - 10, 4)
    y = np.linspace(10, f.Ly - 10, 4)
    X, Y = np.meshgrid(x, y)

    H, K, k1, k2, dirs1, dirs2 = shape_operator_curvatures(f, X, Y)

    assert np.all(np.isfinite(H))
    assert np.allclose(H, 0.5 * (k1 + k2))
    assert np.allclose(K, k1 * k2)
    assert np.all(k1 >= k2 - 1e-12)  # convention: k1 is the larger eigenvalue
    assert dirs1.shape == X.shape + (3,)
    assert dirs2.shape == X.shape + (3,)


def test_shape_operator_curvature_directions_are_unit_tangent_vectors() -> None:
    f = make_surface()
    x = np.linspace(10, f.Lx - 10, 4)
    y = np.linspace(10, f.Ly - 10, 4)
    X, Y = np.meshgrid(x, y)

    _, _, _, _, dirs1, dirs2 = shape_operator_curvatures(f, X, Y)
    fx = f.Zx(X, Y)
    fy = f.Zy(X, Y)

    for dirs in (dirs1, dirs2):
        assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0)
        # Tangency: (dx, dy, dz) must lie in the plane spanned by the surface's
        # own local tangent basis (1, 0, fx) and (0, 1, fy), i.e. dz == fx*dx + fy*dy.
        # Linear in (dx, dy, dz), so it holds after the unit-length renormalization too.
        assert np.allclose(dirs[..., 2], fx * dirs[..., 0] + fy * dirs[..., 1])


def _per_point_curvatures(
    f: Fourier_Series_Function, X: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference: shape_operator_curvatures as a per-grid-point loop with one eig call per point."""
    fx, fy = f.Zx(X, Y), f.Zy(X, Y)
    fxx, fyy, fxy = f.Zxx(X, Y), f.Zyy(X, Y), f.Zxy(X, Y)
    E = 1 + fx**2
    F = fx * fy
    G = 1 + fy**2
    L = fxx / np.sqrt(1 + fx**2 + fy**2)
    M = fxy / np.sqrt(1 + fx**2 + fy**2)
    N = fyy / np.sqrt(1 + fx**2 + fy**2)
    det = E * G - F**2
    S11 = (G * L - F * M) / det
    S12 = (G * M - F * N) / det
    S21 = (-F * L + E * M) / det
    S22 = (-F * M + E * N) / det
    k1 = np.zeros_like(X)
    k2 = np.zeros_like(X)
    dirs1 = np.zeros(X.shape + (3,))
    dirs2 = np.zeros(X.shape + (3,))
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            vals, vecs = np.linalg.eig(np.array([[S11[i, j], S12[i, j]], [S21[i, j], S22[i, j]]]))
            vals = vals.real
            vecs = vecs.real
            order = np.argsort(vals)
            k2[i, j], k1[i, j] = vals[order[0]], vals[order[1]]
            dx2, dy2 = vecs[:, order[0]]
            dx1, dy1 = vecs[:, order[1]]
            dz1 = fx[i, j] * dx1 + fy[i, j] * dy1
            dz2 = fx[i, j] * dx2 + fy[i, j] * dy2
            dirs1[i, j, :] = np.array([dx1, dy1, dz1]) / np.linalg.norm([dx1, dy1, dz1])
            dirs2[i, j, :] = np.array([dx2, dy2, dz2]) / np.linalg.norm([dx2, dy2, dz2])
    return 0.5 * (k1 + k2), k1 * k2, k1, k2, dirs1, dirs2


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(12, 12), (40, 1)])
def test_shape_operator_curvatures_matches_a_per_point_eig_loop_bit_for_bit(dtype: type, shape: tuple[int, int]) -> None:
    # float32 box, coefficients and grid give float32 derivatives and a single-precision eig, as in analyze's unrotated path.
    rng = np.random.default_rng(7)
    Lx, Ly = dtype(150.0), dtype(130.0)
    f = Fourier_Series_Function(Lx, Ly, 3, 2)
    f.setAnm(rng.normal(0.0, 3.0, size=f.Anm.shape).astype(dtype))
    X = rng.uniform(0.0, 150.0, size=shape).astype(dtype)
    Y = rng.uniform(0.0, 130.0, size=shape).astype(dtype)

    result = shape_operator_curvatures(f, X, Y)
    reference = _per_point_curvatures(f, X, Y)

    for got, expected in zip(result, reference, strict=True):
        assert got.dtype == expected.dtype
        assert np.array_equal(got, expected)


def _flat_interp(Lx: float, Ly: float, z: float) -> RectBivariateSpline:
    y = np.linspace(0, Ly, 5)
    x = np.linspace(0, Lx, 5)
    return RectBivariateSpline(y, x, np.full((5, 5), z))


def test_thickness_root_finds_a_root_within_t_max_base() -> None:
    Lx = Ly = 100.0
    interp = _flat_interp(Lx, Ly, z=25.0)  # surface at z=25

    root = _thickness_root(
        interp, mx=50.0, my=50.0, mz=20.0, nx=0.0, ny=0.0, nz=1.0,
        Lx=Lx, Ly=Ly, t_max_base=10.0, upper=True,
    )

    assert root is not None
    assert np.isclose(root, 5.0)  # 20 + 5*1 = 25


def test_thickness_root_rejects_a_root_only_found_via_widening() -> None:
    # The true root sits at t=30, past t_max_base=5 - only the widened
    # brackets (10, 20, 40) can bracket it. A root found only via widening
    # is rejected (None): it's farther than a genuine nearby intersection
    # should be.
    Lx = Ly = 100.0
    interp = _flat_interp(Lx, Ly, z=50.0)

    root = _thickness_root(
        interp, mx=50.0, my=50.0, mz=20.0, nx=0.0, ny=0.0, nz=1.0,
        Lx=Lx, Ly=Ly, t_max_base=5.0, upper=True,
    )

    assert root is None


def test_thickness_root_returns_none_when_no_root_exists_at_any_width() -> None:
    Lx = Ly = 100.0
    interp = _flat_interp(Lx, Ly, z=5000.0)  # unreachable even after 3 widenings

    root = _thickness_root(
        interp, mx=50.0, my=50.0, mz=20.0, nx=0.0, ny=0.0, nz=1.0,
        Lx=Lx, Ly=Ly, t_max_base=5.0, upper=True,
    )

    assert root is None


def test_thickness_root_lower_branch_searches_negative_t() -> None:
    Lx = Ly = 100.0
    interp = _flat_interp(Lx, Ly, z=15.0)

    root = _thickness_root(
        interp, mx=50.0, my=50.0, mz=20.0, nx=0.0, ny=0.0, nz=1.0,
        Lx=Lx, Ly=Ly, t_max_base=10.0, upper=False,
    )

    assert root is not None
    assert np.isclose(root, -5.0)  # 20 + (-5)*1 = 15


def _flat_fourier(Lx: float, Ly: float, z: float) -> Fourier_Series_Function:
    f = Fourier_Series_Function(Lx, Ly, 0, 0)  # Nx=Ny=0 -> Anm is just the DC (constant) term
    f.setAnm(np.array([[z]]))
    return f


def test_surface_normal_is_unit_length() -> None:
    f = make_surface()
    n = surface_normal(f, 30.0, 40.0)
    assert np.isclose(np.linalg.norm(n), 1.0)


def test_surface_normal_matches_the_gradient_formula() -> None:
    f = make_surface()
    x, y = 30.0, 40.0
    n = surface_normal(f, x, y)
    zx = float(f.Zx(np.asarray(x), np.asarray(y)))
    zy = float(f.Zy(np.asarray(x), np.asarray(y)))
    expected = np.array([-zx, -zy, 1.0])
    expected /= np.linalg.norm(expected)
    assert np.allclose(n, expected)


def test_surface_normal_flat_surface_points_straight_up() -> None:
    f = _flat_fourier(100.0, 80.0, z=25.0)
    assert np.allclose(surface_normal(f, 30.0, 40.0), [0.0, 0.0, 1.0])


def test_nearest_surface_intersection_finds_a_root_above_the_query_point() -> None:
    Lx = Ly = 100.0
    f = _flat_fourier(Lx, Ly, z=25.0)
    t = nearest_surface_intersection(f, 50.0, 50.0, 20.0, 0.0, 0.0, 1.0, Lx, Ly, t_max_base=10.0)
    assert t is not None
    assert np.isclose(t, 5.0)  # 20 + 5*1 = 25


def test_nearest_surface_intersection_finds_a_root_below_the_query_point() -> None:
    # Unlike _thickness_root (which needs an `upper` flag to know which
    # direction to search), this tries both directions itself - the same
    # (0.0, 0.0, 1.0) normal finds a root whether the surface is above or
    # below the query point.
    Lx = Ly = 100.0
    f = _flat_fourier(Lx, Ly, z=15.0)
    t = nearest_surface_intersection(f, 50.0, 50.0, 20.0, 0.0, 0.0, 1.0, Lx, Ly, t_max_base=10.0)
    assert t is not None
    assert np.isclose(t, -5.0)  # 20 + (-5)*1 = 15


def test_nearest_surface_intersection_returns_none_when_unreachable() -> None:
    Lx = Ly = 100.0
    f = _flat_fourier(Lx, Ly, z=5000.0)
    t = nearest_surface_intersection(f, 50.0, 50.0, 20.0, 0.0, 0.0, 1.0, Lx, Ly, t_max_base=5.0)
    assert t is None


def _trig_residual(
    a: np.ndarray, w: np.ndarray, shift: np.ndarray, nan_above: np.ndarray, t: np.ndarray, idx: np.ndarray
) -> np.ndarray:
    """Problem idx[k]'s residual at t[k]: a sum of sines plus a slope, NaN above nan_above[idx[k]]."""
    value = shift[idx] + (a[idx] * np.sin(w[idx] * t[:, None])).sum(axis=1) + 0.1 * t
    return np.where(t > nan_above[idx], np.nan, value)


def _scalar_residual(t: float, residual: partial, index: np.ndarray) -> float:
    """One problem's residual at a scalar t, as scipy's brentq calls it."""
    return float(residual(np.array([t]), index)[0])


@pytest.mark.parametrize("seed", [0, 1])
def test_brentq_per_point_matches_scipy_brentq_bit_for_bit(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 3000
    a = rng.normal(size=(n, 4))
    w = rng.uniform(0.2, 3.0, size=(n, 4))
    shift = rng.normal(scale=0.3, size=n)
    shift[:50] = 0.0  # residual exactly 0 at t=0
    nan_above = np.full(n, np.inf)
    nan_above[50:300] = rng.uniform(-6, 6, size=250)
    xa = rng.uniform(-6, 0, size=n)
    xb = rng.uniform(0, 6, size=n)
    xa[:100] = 0.0
    residual = partial(_trig_residual, a, w, shift, nan_above)

    roots, found = brentq_per_point(residual, xa, xb)

    n_roots = 0
    for k in range(n):
        try:
            expected = brentq(_scalar_residual, xa[k], xb[k], args=(residual, np.array([k])))
        except ValueError:
            assert not found[k] and np.isnan(roots[k])
            continue
        n_roots += 1
        assert found[k]
        assert np.float64(expected).tobytes() == roots[k].tobytes()
    # Both outcomes are well represented.
    assert 0.3 * n < n_roots < 0.8 * n


def _flat_height(z: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.full(np.shape(x), z)


def test_thickness_roots_keeps_roots_within_t_max_base_and_rejects_the_rest() -> None:
    # Rays straight up from z=20 at four points; surfaces at z=25 (root 5),
    # z=50 (root 30, reached only by widening, so rejected) and z=5000 (no root).
    mx = np.array([10.0, 20.0, 30.0, 40.0])
    my = np.zeros(4)
    mz = np.full(4, 20.0)
    nx, ny, nz = np.zeros(4), np.zeros(4), np.ones(4)
    expected = {25.0: 5.0, 50.0: np.nan, 5000.0: np.nan}
    for z, root in expected.items():
        roots = thickness_roots(partial(_flat_height, z), mx, my, mz, nx, ny, nz, t_max_base=10.0, upper=True)
        assert np.allclose(roots, root, equal_nan=True)
    roots = thickness_roots(partial(_flat_height, 15.0), mx, my, mz, nx, ny, nz, t_max_base=10.0, upper=False)
    assert np.allclose(roots, -5.0)


def _sine_bilayer(L: float, amplitude: float, half: float, diagonal: bool) -> tuple[np.ndarray, np.ndarray]:
    """Anm (Nx = Ny = 1) of the upper and lower surfaces +-half + amplitude*sin(k*x), or sin(k*(x + y)) if diagonal."""
    surfaces = []
    i, j = (1, 1) if diagonal else (1, 0)
    for offset in (half, -half):
        anm = np.zeros((3, 3))
        anm[1, 1] = offset
        anm[1 + i, 1 + j] = amplitude / 2
        anm[1 - i, 1 - j] = -amplitude / 2
        surfaces.append(anm)
    return surfaces[0], surfaces[1]


def _sine_ray_residual(
    t: float, x0: float, y0: float, z0: float, n: np.ndarray, offset: float, amplitude: float, k: float, diagonal: bool
) -> float:
    x, y = x0 + t * n[0], y0 + t * n[1]
    return z0 + t * n[2] - (offset + amplitude * np.sin(k * (x + y) if diagonal else k * x))


def _exact_sine_thickness(
    X: np.ndarray, Y: np.ndarray, L: float, amplitude: float, half: float, diagonal: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Thickness along the middle surface's normal at each (X, Y), and the x where its upper and lower rays end."""
    k = 2 * np.pi / L
    thickness = np.zeros(X.shape)
    reach = np.zeros((2, *X.shape))
    for idx in np.ndindex(X.shape):
        phase = k * (X[idx] + Y[idx]) if diagonal else k * X[idx]
        slope = amplitude * k * np.cos(phase)
        n = np.array([-slope, -slope if diagonal else 0.0, 1.0])
        n /= np.linalg.norm(n)
        z0 = amplitude * np.sin(phase)
        args = (X[idx], Y[idx], z0, n, amplitude, k, diagonal)
        t_upper = brentq(_sine_ray_residual, 0.0, 4 * half, args=(*args[:4], half, *args[4:]), xtol=1e-13)
        t_lower = brentq(_sine_ray_residual, -4 * half, 0.0, args=(*args[:4], -half, *args[4:]), xtol=1e-13)
        thickness[idx] = t_upper - t_lower
        reach[(0, *idx)] = X[idx] + t_upper * n[0]
        reach[(1, *idx)] = X[idx] + t_lower * n[0]
    return thickness, reach


@pytest.mark.parametrize("diagonal", [False, True])
def test_thickness_roots_follow_a_sine_bilayer_across_the_box_edges(diagonal: bool) -> None:
    L, amplitude, half = 300.0, 60.0, 20.0
    upper_anm, lower_anm = _sine_bilayer(L, amplitude, half, diagonal)
    surfaces = []
    for anm in (upper_anm, lower_anm):
        surface = Fourier_Series_Function(L, L, 1, 1)
        surface.setAnm(anm)
        surfaces.append(Fourier_Phasor_Evaluator(surface))
    x = np.linspace(0, L, 40, endpoint=False)
    X, Y = np.meshgrid(x, x)
    z_upper, z_lower = surfaces[0].Z(X, Y), surfaces[1].Z(X, Y)
    (zx_upper, zy_upper), (zx_lower, zy_lower) = surfaces[0].gradient(X, Y), surfaces[1].gradient(X, Y)
    normals = np.stack((-(zx_upper + zx_lower) / 2, -(zy_upper + zy_lower) / 2, np.ones_like(X)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    rays = (X, Y, (z_upper + z_lower) / 2, normals[..., 0], normals[..., 1], normals[..., 2], 4 * half)

    thickness = (
        thickness_roots(surfaces[0].Z, *rays, upper=True) - thickness_roots(surfaces[1].Z, *rays, upper=False)
    )

    expected, reach = _exact_sine_thickness(X, Y, L, amplitude, half, diagonal)
    # Some rays end beyond each side of the box.
    assert np.any(reach < 0.0) and np.any(reach >= L)
    assert np.allclose(thickness, expected, rtol=0.0, atol=1e-9)


def _sine_sft(L: float, amplitude: float, half: float, theta: float) -> SFT:
    """One-frame SFT of the axis-aligned sine bilayer, rotated by `theta` as fourier_build's q_mn records it."""
    upper_anm, lower_anm = _sine_bilayer(L, amplitude, half, diagonal=False)
    sft = SFT()
    sft.frame_indices = np.array([0])
    sft.dimensions = np.array([[L, L, 100.0]])
    sft.A_mn = np.stack((upper_anm, lower_anm, (upper_anm + lower_anm) / 2))[None]
    sft.q_mn = np.zeros((1, 2, 3, 3))
    sft.q_mn[0, 0, 1, 0] = 2 * np.pi / L * np.cos(theta)
    sft.q_mn[0, 1, 1, 0] = 2 * np.pi / L * np.sin(theta)
    sft.lambda_x = sft.lambda_y = L / 10
    return sft


@pytest.mark.parametrize("theta", [0.0, 0.4])
def test_analysis_thickness_of_a_sine_bilayer_is_exact_with_and_without_rotation(tmp_path, theta: float) -> None:
    # theta 0.0 runs analysis unrotated; with --rotate each output point is the as-fit point rotated_grid maps it to.
    L, amplitude, half, gridsize = 300.0, 60.0, 20.0, 40
    sft = _sine_sft(L, amplitude, half, theta)
    args = argparse.Namespace(out=str(tmp_path), rotate=theta != 0.0, gridsize=gridsize, lambda_x=None, lambda_y=None)

    analysis(None, sft, ("thickness",), args)

    thickness = np.load(tmp_path / "0_thickness.npy") * 10
    x = np.linspace(0, L, gridsize, endpoint=False)
    X, Y = np.meshgrid(x, x)
    X_eval, Y_eval = rotated_grid(X, Y, L / 2, L / 2, theta) if theta else (X, Y)
    expected, _ = _exact_sine_thickness(X_eval, Y_eval, L, amplitude, half, diagonal=False)
    if theta:
        expected = circle_cutter(expected, np.array([L, L]))
    assert np.array_equal(np.isnan(thickness), np.isnan(expected))
    assert np.allclose(thickness, expected, rtol=0.0, atol=1e-9, equal_nan=True)
