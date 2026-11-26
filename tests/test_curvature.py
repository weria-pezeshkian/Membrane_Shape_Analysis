"""Tests for shape_operator_curvatures, f/_thickness_root (the per-point
brentq root search for a ray-surface intersection along a local normal),
and brentq_per_point/thickness_roots, which analyze/analyze.py uses to
compute bilayer thickness for every grid point at once.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

from CALM.analyze.analyze import periodic_gradient
from CALM.core.curvature import (
    _thickness_root,
    brentq_per_point,
    nearest_surface_intersection,
    shape_operator_curvatures,
    surface_normal,
    thickness_roots,
)
from CALM.core.fourier_core import Fourier_Series_Function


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


def _trig_residual(a: np.ndarray, w: np.ndarray, shift: np.ndarray, nan_above: np.ndarray, t: np.ndarray, idx: np.ndarray) -> np.ndarray:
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


def _thickness_setup(dtype: type, base_scale: float) -> tuple:
    """analysis's thickness inputs for a wavy bilayer on a dtype grid."""
    rng = np.random.default_rng(11)
    Lx, Ly = dtype(150.0), dtype(130.0)
    x = np.linspace(0, Lx, 30, endpoint=False)
    y = np.linspace(0, Ly, 30, endpoint=False)
    X, Y = np.meshgrid(x, y)
    heights = []
    for offset in (20.0, -20.0):
        surface = Fourier_Series_Function(Lx, Ly, 3, 3)
        anm = rng.normal(0.0, 1.5, size=surface.Anm.shape)
        anm[3, 3] = offset
        surface.setAnm(anm)
        heights.append(surface.Z(X, Y))
    Z1, Z2 = heights
    Zmid = (Z1 + Z2) / 2
    dz_dy, dz_dx = periodic_gradient(Zmid, Lx / 29, Ly / 29)
    N = np.stack((-dz_dx, -dz_dy, np.ones_like(Zmid)), axis=-1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    interps = (RectBivariateSpline(Y[:, 0], X[0, :], Z1), RectBivariateSpline(Y[:, 0], X[0, :], Z2))
    t_max_base = np.nanmax(np.abs(Z1 - Z2)) * 2 * base_scale
    return X, Y, Zmid, N, interps, Lx, Ly, t_max_base


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("base_scale", [1.0, 0.3])
def test_thickness_roots_matches_thickness_root_bit_for_bit(dtype: type, base_scale: float) -> None:
    # base_scale 0.3 puts many roots past t_max_base, reached only by widening and then rejected.
    X, Y, Zmid, N, interps, Lx, Ly, t_max_base = _thickness_setup(dtype, base_scale)

    for interp, upper in zip(interps, (True, False), strict=True):
        roots = thickness_roots(interp, X, Y, Zmid, N[..., 0], N[..., 1], N[..., 2], Lx, Ly, t_max_base, upper=upper)
        assert roots.shape == X.shape
        n_none = 0
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                nx, ny, nz = N[i, j]
                expected = _thickness_root(interp, X[i, j], Y[i, j], Zmid[i, j], nx, ny, nz, Lx, Ly, t_max_base, upper=upper)
                if expected is None:
                    n_none += 1
                    assert np.isnan(roots[i, j])
                else:
                    assert np.float64(expected).tobytes() == roots[i, j].tobytes()
        if base_scale < 1.0:
            assert 0 < n_none < X.size
