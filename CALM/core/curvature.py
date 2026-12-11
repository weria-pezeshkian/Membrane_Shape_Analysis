from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

from .fourier_core import Fourier_Series_Function

# scipy.optimize.brentq's default xtol, rtol and maxiter.
BRENTQ_XTOL = 2e-12
BRENTQ_RTOL = 4 * np.finfo(float).eps
BRENTQ_MAXITER = 100


def _unit_tangents(vecs: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """Per point, (dx, dy, fx*dx + fy*dy) from in-plane eigenvectors `vecs` (..., 2), divided by its length.

    The length is sqrt(np.vecdot(t, t)), which equals np.linalg.norm of the
    single 3-vector bit for bit.
    """
    dx = vecs[..., 0]
    dy = vecs[..., 1]
    tangents = np.stack((dx, dy, fx * dx + fy * dy), axis=-1)
    return tangents / np.sqrt(np.vecdot(tangents, tangents))[..., None]


def shape_operator_curvatures(
    surface: Fourier_Series_Function, X: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Curvature of `surface` at grid points (X, Y) via the shape operator.

    All grid points' 2x2 shape operators are solved in one batched
    `np.linalg.eig` call, which runs the same LAPACK routine on each matrix
    as a per-point call does.

    Returns:
        H: mean curvature
        K: gaussian curvature
        k1, k2: principal curvatures, ordered k1 >= k2, in X's dtype
        dirs1, dirs2: principal directions as unit 3D tangent vectors on the surface, float64
    """
    return curvatures_from_derivatives(*surface.derivatives(X, Y), X.dtype)


def curvatures_from_derivatives(
    fx: np.ndarray, fy: np.ndarray, fxx: np.ndarray, fyy: np.ndarray, fxy: np.ndarray, dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`shape_operator_curvatures` from the surface's (Zx, Zy, Zxx, Zyy, Zxy); k1, k2 in `dtype`."""
    # First fundamental form
    E = 1 + fx**2
    F = fx * fy
    G = 1 + fy**2

    # Second fundamental form
    L = fxx / np.sqrt(1 + fx**2 + fy**2)
    M = fxy / np.sqrt(1 + fx**2 + fy**2)
    N = fyy / np.sqrt(1 + fx**2 + fy**2)

    # Shape operator, S = (first fundamental form)^-1 (second fundamental form)
    det = E * G - F**2
    S11 = (G * L - F * M) / det
    S12 = (G * M - F * N) / det
    S21 = (-F * L + E * M) / det
    S22 = (-F * M + E * N) / det

    S = np.stack((np.stack((S11, S12), axis=-1), np.stack((S21, S22), axis=-1)), axis=-2)
    vals, vecs = np.linalg.eig(S)
    vals = vals.real
    vecs = vecs.real

    # Index of each point's smaller (k2) and larger (k1) eigenvalue; equal values keep index order, as np.argsort does.
    low = (vals[..., 0] > vals[..., 1]).astype(np.intp)
    high = 1 - low
    k2 = np.take_along_axis(vals, low[..., None], axis=-1)[..., 0].astype(dtype)
    k1 = np.take_along_axis(vals, high[..., None], axis=-1)[..., 0].astype(dtype)
    # Eigenvectors are the columns of vecs, so the index selects along the last axis.
    vecs2 = np.take_along_axis(vecs, low[..., None, None], axis=-1)[..., 0]
    vecs1 = np.take_along_axis(vecs, high[..., None, None], axis=-1)[..., 0]
    dirs1 = _unit_tangents(vecs1, fx, fy).astype(float)
    dirs2 = _unit_tangents(vecs2, fx, fy).astype(float)

    H = 0.5 * (k1 + k2)
    K = k1 * k2

    return H, K, k1, k2, dirs1, dirs2


def f(
    t: float,
    interp: RectBivariateSpline,
    mx: float, my: float, mz: float,
    nx: float, ny: float, nz: float,
    Lx: float, Ly: float,
) -> float:
    """Root function for brentq: signed distance along a normal ray between
    a query point and the interpolated surface."""
    xq = mx + t * nx
    yq = my + t * ny
    zq = mz + t * nz

    xq = np.mod(xq, Lx)
    yq = np.mod(yq, Ly)

    return zq - interp(yq, xq, grid=False)[()]


def surface_normal(surface: Any, x: float, y: float) -> np.ndarray:
    """Unit normal of `surface` (e.g. a Fourier_Series_Function) at (x, y), from its own analytic
    gradient: (-Zx, -Zy, 1), normalized - the same sign convention analyze.py's thickness
    calculation already uses for the middle surface, evaluated here directly from `surface`'s own
    Zx/Zy rather than a discrete grid gradient, and for any surface (upper or lower), not just the
    middle."""
    zx = float(surface.Zx(np.asarray(x), np.asarray(y)))
    zy = float(surface.Zy(np.asarray(x), np.asarray(y)))
    n = np.array([-zx, -zy, 1.0])
    return n / np.linalg.norm(n)


def _surface_root(
    t: float, surface: Any,
    mx: float, my: float, mz: float,
    nx: float, ny: float, nz: float,
    Lx: float, Ly: float,
) -> float:
    """Root function for brentq: signed distance along a normal ray between a query point and
    `surface`'s own analytic height - the same idea as `f` above, but evaluating `surface.Z`
    directly (e.g. a Fourier_Series_Function) rather than through a RectBivariateSpline, so no
    separate discretize-then-interpolate step is needed."""
    xq = np.mod(mx + t * nx, Lx)
    yq = np.mod(my + t * ny, Ly)
    zq = mz + t * nz
    return float(zq - surface.Z(np.asarray(xq), np.asarray(yq)))


def nearest_surface_intersection(
    surface: Any,
    mx: float, my: float, mz: float,
    nx: float, ny: float, nz: float,
    Lx: float, Ly: float,
    t_max_base: float,
) -> float | None:
    """Signed distance t along the normal ray (mx,my,mz)+t*(nx,ny,nz) to `surface`'s own height -
    whichever of the two directions (t>0, t<0) crosses closer to the query point - widening the
    search bracket up to 3 times (matching `_thickness_root`'s own widening) if neither direction
    brackets a root at the current width.

    Unlike `_thickness_root` (which always starts on the middle surface, so it already knows
    upper lies in the t>0 direction and lower in t<0), the query point here can be an arbitrary
    point - e.g. a protein atom that might sit on either side of `surface`, at any distance from
    it - so both directions are tried and the smaller-magnitude root wins.

    Unlike `_thickness_root`, a root found only via widening is NOT rejected for being far from
    the query point: how far the query point is from `surface` is meaningless on its own here
    (the caller decides what, if anything, that distance should be used for) - this only ever
    reports whether a crossing exists at all, and where. `t_max_base` only sets the starting
    search width; widening exists purely to help `brentq` bracket a genuine root, not to bound
    how far away an accepted one may be.

    Returns None only if every widened bracket, in both directions, still fails to bracket any
    root at all.
    """
    t_max = t_max_base
    for _ in range(4):
        candidates = []
        for lo, hi in ((0.0, t_max), (-t_max, 0.0)):
            try:
                candidates.append(brentq(_surface_root, lo, hi, args=(surface, mx, my, mz, nx, ny, nz, Lx, Ly)))
            except ValueError:
                continue
        if candidates:
            return min(candidates, key=abs)
        t_max *= 2
    return None


def _thickness_root(
    interp: RectBivariateSpline,
    mx: float, my: float, mz: float,
    nx: float, ny: float, nz: float,
    Lx: float, Ly: float,
    t_max_base: float,
    upper: bool,
) -> float | None:
    """Root of `f` along the local normal ray, widening the search bracket up to 3 times if the previous one fails to bracket a root.

    A root is only accepted if it falls within the original, un-widened
    `t_max_base` of the query point, so a genuine nearby surface
    intersection is comfortably inside it. The wider brackets (2x, 4x, 8x)
    exist only to help `brentq` find a sign change to bracket; a root that
    only exists that much farther out most likely crosses an unrelated,
    distant part of the periodic surface rather than the true nearby one,
    so it's treated the same as a bracket that never found a root at all.

    Returns None if every widened bracket (t_max_base, 2x, 4x, 8x) still
    fails to bracket a root, or if the only root found lies beyond
    `t_max_base` itself.
    """
    t_max = t_max_base
    for _ in range(4):
        try:
            if upper:
                root = brentq(f, 0.0, t_max, args=(interp, mx, my, mz, nx, ny, nz, Lx, Ly))
            else:
                root = brentq(f, -t_max, 0.0, args=(interp, mx, my, mz, nx, ny, nz, Lx, Ly))
            return root if abs(root) <= t_max_base else None
        except ValueError:
            t_max *= 2
    return None


def brentq_per_point(
    residual: Callable[[np.ndarray, np.ndarray], np.ndarray], xa: np.ndarray, xb: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Brent's method on many independent brackets [xa[k], xb[k]] at once.

    `residual(t, idx)` returns problem idx[k]'s residual at t[k]. Each problem
    takes the steps of scipy.optimize.brentq's C routine with its default
    tolerances, one array operation per statement of that routine, so every
    root equals brentq's bit for bit.

    Returns (roots, found). found[k] is False where brentq raises ValueError
    (no sign change between xa[k] and xb[k], or a NaN residual), and roots[k]
    is NaN there. Raises RuntimeError where brentq does: a problem still
    unconverged after BRENTQ_MAXITER iterations.
    """
    roots = np.full(xa.size, np.nan)
    found = np.zeros(xa.size, dtype=bool)
    idx = np.arange(xa.size)
    xpre = np.asarray(xa, dtype=float)
    xcur = np.asarray(xb, dtype=float)
    fpre = residual(xpre, idx)
    fcur = residual(xcur, idx)
    evaluated = ~(np.isnan(fpre) | np.isnan(fcur))
    at_pre = evaluated & (fpre == 0)
    at_cur = evaluated & ~at_pre & (fcur == 0)
    roots[at_pre] = xpre[at_pre]
    roots[at_cur] = xcur[at_cur]
    found[at_pre | at_cur] = True

    active = evaluated & ~at_pre & ~at_cur & (np.signbit(fpre) != np.signbit(fcur))
    idx = idx[active]
    xpre, xcur, fpre, fcur = xpre[active], xcur[active], fpre[active], fcur[active]
    xblk = np.zeros(idx.size)
    fblk = np.zeros(idx.size)
    spre = np.zeros(idx.size)
    scur = np.zeros(idx.size)
    # Both step formulas are computed for every problem and np.where keeps the
    # one brentq takes, so the other may divide by zero without effect.
    with np.errstate(all="ignore"):
        for _ in range(BRENTQ_MAXITER):
            if idx.size == 0:
                break
            bracket = (fpre != 0) & (fcur != 0) & (np.signbit(fpre) != np.signbit(fcur))
            xblk = np.where(bracket, xpre, xblk)
            fblk = np.where(bracket, fpre, fblk)
            step = xcur - xpre
            spre = np.where(bracket, step, spre)
            scur = np.where(bracket, step, scur)

            swap = np.abs(fblk) < np.abs(fcur)
            xpre = np.where(swap, xcur, xpre)
            xcur = np.where(swap, xblk, xcur)
            xblk = np.where(swap, xpre, xblk)
            fpre = np.where(swap, fcur, fpre)
            fcur = np.where(swap, fblk, fcur)
            fblk = np.where(swap, fpre, fblk)

            delta = (BRENTQ_XTOL + BRENTQ_RTOL * np.abs(xcur)) / 2
            sbis = (xblk - xcur) / 2
            converged = (fcur == 0) | (np.abs(sbis) < delta)
            roots[idx[converged]] = xcur[converged]
            found[idx[converged]] = True
            going = ~converged
            idx = idx[going]
            xpre, xcur, xblk = xpre[going], xcur[going], xblk[going]
            fpre, fcur, fblk = fpre[going], fcur[going], fblk[going]
            spre, scur, delta, sbis = spre[going], scur[going], delta[going], sbis[going]

            interpolate = (np.abs(spre) > delta) & (np.abs(fcur) < np.abs(fpre))
            secant = -fcur * (xcur - xpre) / (fcur - fpre)
            dpre = (fpre - fcur) / (xpre - xcur)
            dblk = (fblk - fcur) / (xblk - xcur)
            inverse_quadratic = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            stry = np.where(xpre == xblk, secant, inverse_quadratic)
            limit_spre = np.abs(spre)
            limit_sbis = 3 * np.abs(sbis) - delta
            short = interpolate & (2 * np.abs(stry) < np.where(limit_spre < limit_sbis, limit_spre, limit_sbis))
            spre = np.where(short, scur, sbis)
            scur = np.where(short, stry, sbis)

            xpre = xcur
            fpre = fcur
            xcur = np.where(np.abs(scur) > delta, xcur + scur, xcur + np.where(sbis > 0, delta, -delta))
            fcur = residual(xcur, idx)
            evaluated = ~np.isnan(fcur)
            idx = idx[evaluated]
            xpre, xcur, xblk = xpre[evaluated], xcur[evaluated], xblk[evaluated]
            fpre, fcur, fblk = fpre[evaluated], fcur[evaluated], fblk[evaluated]
            spre, scur = spre[evaluated], scur[evaluated]
    if idx.size:
        raise RuntimeError(f"Failed to converge after {BRENTQ_MAXITER} iterations")
    return roots, found


def _ray_residuals(
    height: Callable[[np.ndarray, np.ndarray], np.ndarray],
    mx: np.ndarray, my: np.ndarray, mz: np.ndarray,
    nx: np.ndarray, ny: np.ndarray, nz: np.ndarray,
    t: np.ndarray, idx: np.ndarray,
) -> np.ndarray:
    """Height of the ray point idx[k] at t[k] above `height`'s surface, all points in one call."""
    return mz[idx] + t * nz[idx] - height(mx[idx] + t * nx[idx], my[idx] + t * ny[idx])


def thickness_roots(
    height: Callable[[np.ndarray, np.ndarray], np.ndarray],
    mx: np.ndarray, my: np.ndarray, mz: np.ndarray,
    nx: np.ndarray, ny: np.ndarray, nz: np.ndarray,
    t_max_base: float,
    upper: bool,
) -> np.ndarray:
    """Per point, the signed distance t at which the ray (mx, my, mz) + t*(nx, ny, nz) crosses `height(x, y)`.

    `height` takes and returns arrays and is evaluated at the ray points
    themselves, so a periodic surface (e.g. `Fourier_Phasor_Evaluator.Z`)
    is followed across the box edges. The search is `_thickness_root`'s:
    bracket [0, t_max] (upper) or [-t_max, 0] (lower), t_max doubled up to
    3 times while no bracket holds a sign change, all points still without
    a result searched together by `brentq_per_point`. NaN where no bracket
    holds a root, or where the root lies beyond `t_max_base`.
    """
    shape = np.shape(mx)
    mx, my, mz, nx, ny, nz = (np.ravel(a) for a in (mx, my, mz, nx, ny, nz))
    result = np.full(mx.size, np.nan)
    pending = np.arange(mx.size)
    t_max = t_max_base
    for _ in range(4):
        if pending.size == 0:
            break
        residual = partial(
            _ray_residuals, height, mx[pending], my[pending], mz[pending], nx[pending], ny[pending], nz[pending],
        )
        far = np.full(pending.size, t_max, dtype=float)
        zero = np.zeros(pending.size)
        roots, found = brentq_per_point(residual, zero, far) if upper else brentq_per_point(residual, -far, zero)
        result[pending[found]] = np.where(np.abs(roots[found]) <= t_max_base, roots[found], np.nan)
        pending = pending[~found]
        t_max *= 2
    return result.reshape(shape)


if __name__ == "__main__":
    pass
