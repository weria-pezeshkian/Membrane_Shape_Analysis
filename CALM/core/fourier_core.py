from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def get_fourier_modes(
    box_size: Sequence[float],
    lambda_x: float | None = None,
    lambda_y: float | None = None,
    diagnostics: list[tuple[str, str]] | None = None,
) -> tuple[int, int]:
    """Mode counts (Nx, Ny) for a box, from wavelength scales lambda_x/lambda_y (nm).

    Nx = int(Lx / (lambda_x * 10)), floored to 1; Ny likewise. Defaults to
    (3, 3) if a wavelength isn't given.

    Runs inside a per-frame worker process (via `_one_frame`). When
    `diagnostics` is given, a `(level, message)` pair is appended to it
    whenever Nx or Ny had to be floored to 1; the caller collects these
    across frames and logs them once back in the main process, keeping
    every write to the replay log single-process.
    """
    Lx, Ly = box_size[:2]

    if lambda_x is None:
        Nx = 3
    else:
        lambda_x_A = lambda_x * 10
        Nx = int(Lx / lambda_x_A)
        if Nx == 0:
            Nx = 1
            if diagnostics is not None:
                diagnostics.append((
                    "warning", "lambda_x is too large for this box (Nx would be 0) - corrected to Nx=1"
                ))

    if lambda_y is None:
        Ny = 3
    else:
        lambda_y_A = lambda_y * 10
        Ny = int(Ly / lambda_y_A)
        if Ny == 0:
            Ny = 1
            if diagnostics is not None:
                diagnostics.append((
                    "warning", "lambda_y is too large for this box (Ny would be 0) - corrected to Ny=1"
                ))
    return Nx, Ny


# The long-standing output-grid default, kept as a floor even when Nx/Ny
# alone would need fewer points - a generous evaluation grid independent of
# the fit's own resolution has always been this codebase's default, and
# this only ever raises it further, never lowers it below this.
DEFAULT_GRIDSIZE = 100


def resolve_build_gridsize(gridsize: int | None, Nx: int, Ny: int) -> int:
    """`gridsize` unchanged if given; otherwise `DEFAULT_GRIDSIZE`, raised only as far as Nyquist requires.

    The fit's own shortest representable wavelength is Lx/Nx (or Ly/Ny) -
    representing it on the output evaluation grid without aliasing needs at
    least 2 grid points per wavelength (Nyquist), i.e. gridsize >= 2*Nx and
    >= 2*Ny. `DEFAULT_GRIDSIZE` already covers that for a typical Nx/Ny
    (<=50), but a finer fit - e.g. from an auto-selected lambda on a large
    box - can need more; this fills in `max(DEFAULT_GRIDSIZE, 2*max(Nx, Ny))`
    whenever `gridsize` wasn't given explicitly, so the output grid is never
    silently coarser than the fit it's sampling. An explicitly given
    `gridsize` is returned untouched either way - this only ever fills in a
    sensible value for "not given", never overrides a real choice.
    """
    if gridsize is not None:
        return gridsize
    return max(DEFAULT_GRIDSIZE, 2 * max(Nx, Ny))


class Fourier_Series_Function:
    """A 2D Fourier series surface Z(x, y) = sum_ij Anm[i,j] * (cos + sin)(q0*i*x + p0*j*y)."""

    def __init__(self, Lx: float, Ly: float, Nx: int, Ny: int) -> None:
        self.Lx = Lx
        self.Ly = Ly
        self.Nx = Nx
        self.Ny = Ny
        self.q0 = 2 * np.pi / Lx
        self.p0 = 2 * np.pi / Ly
        self.Anm = np.zeros((2 * Nx + 1, 2 * Ny + 1))

    def setAnm(self, Anm: np.ndarray) -> None:
        self.Anm = Anm

    def Z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # np.cos/np.sin always produce float64 terms, so the accumulator is
        # forced to dtype=float here to match, independent of x's own dtype.
        g = np.zeros_like(x, dtype=float)
        for i in range(-self.Nx, self.Nx + 1):
            for j in range(-self.Ny, self.Ny + 1):
                idx_i = i + self.Nx
                idx_j = j + self.Ny
                g += self.Anm[idx_i, idx_j] * (
                    np.cos(self.q0 * i * x + self.p0 * j * y) +
                    np.sin(self.q0 * i * x + self.p0 * j * y)
                )
        return g

    def Zx(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gx = np.zeros_like(x)
        for i in range(-self.Nx, self.Nx + 1):
            for j in range(-self.Ny, self.Ny + 1):
                idx_i = i + self.Nx
                idx_j = j + self.Ny
                gx += self.Anm[idx_i, idx_j] * self.q0 * i * (
                    np.cos(self.q0 * i * x + self.p0 * j * y) -
                    np.sin(self.q0 * i * x + self.p0 * j * y)
                )
        return gx

    def Zy(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gy = np.zeros_like(y)
        for i in range(-self.Nx, self.Nx + 1):
            for j in range(-self.Ny, self.Ny + 1):
                idx_i = i + self.Nx
                idx_j = j + self.Ny
                gy += self.Anm[idx_i, idx_j] * self.p0 * j * (
                    np.cos(self.q0 * i * x + self.p0 * j * y) -
                    np.sin(self.q0 * i * x + self.p0 * j * y)
                )
        return gy

    def Zxx(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gxx = np.zeros_like(x)
        for i in range(-self.Nx, self.Nx + 1):
            for j in range(-self.Ny, self.Ny + 1):
                idx_i = i + self.Nx
                idx_j = j + self.Ny
                gxx -= self.Anm[idx_i, idx_j] * self.q0 ** 2 * i ** 2 * (
                    np.cos(self.q0 * i * x + self.p0 * j * y) +
                    np.sin(self.q0 * i * x + self.p0 * j * y)
                )
        return gxx

    def Zyy(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gyy = np.zeros_like(y)
        for i in range(-self.Nx, self.Nx + 1):
            for j in range(-self.Ny, self.Ny + 1):
                idx_i = i + self.Nx
                idx_j = j + self.Ny
                gyy -= self.Anm[idx_i, idx_j] * self.p0 ** 2 * j ** 2 * (
                    np.cos(self.q0 * i * x + self.p0 * j * y) +
                    np.sin(self.q0 * i * x + self.p0 * j * y)
                )
        return gyy

    def Zxy(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gxy = np.zeros_like(y)
        for i in range(-self.Nx, self.Nx + 1):
            for j in range(-self.Ny, self.Ny + 1):
                idx_i = i + self.Nx
                idx_j = j + self.Ny
                gxy -= self.Anm[idx_i, idx_j] * self.q0 * self.p0 * i * j * (
                    np.cos(self.q0 * i * x + self.p0 * j * y) +
                    np.sin(self.q0 * i * x + self.p0 * j * y)
                )
        return gxy

    def derivatives(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(Zx, Zy, Zxx, Zyy, Zxy), bit-identical to the five separate methods.

        Evaluates cos and sin once per mode and shares them across all five
        sums; every term uses the same expression and every sum the same
        mode order as its own method.
        """
        gx = np.zeros_like(x)
        gy = np.zeros_like(y)
        gxx = np.zeros_like(x)
        gyy = np.zeros_like(y)
        gxy = np.zeros_like(y)
        for i in range(-self.Nx, self.Nx + 1):
            for j in range(-self.Ny, self.Ny + 1):
                a = self.Anm[i + self.Nx, j + self.Ny]
                phase = self.q0 * i * x + self.p0 * j * y
                cos_phase = np.cos(phase)
                sin_phase = np.sin(phase)
                cos_minus_sin = cos_phase - sin_phase
                cos_plus_sin = cos_phase + sin_phase
                gx += a * self.q0 * i * cos_minus_sin
                gy += a * self.p0 * j * cos_minus_sin
                gxx -= a * self.q0 ** 2 * i ** 2 * cos_plus_sin
                gyy -= a * self.p0 ** 2 * j ** 2 * cos_plus_sin
                gxy -= a * self.q0 * self.p0 * i * j * cos_plus_sin
        return gx, gy, gxx, gyy, gxy


def evaluate_surfaces(
    height_surfaces: Sequence[Fourier_Series_Function],
    derivative_surfaces: Sequence[Fourier_Series_Function],
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """`Z` of each height surface and `derivatives` of each derivative surface at (x, y).

    All surfaces share one box and mode count, so each mode's phase, cos and
    sin are computed once and used in every sum. Every sum takes the terms
    and mode order of its own method, so results are bit-identical to it.
    """
    first = [*height_surfaces, *derivative_surfaces][0]
    heights = [np.zeros_like(x, dtype=float) for _ in height_surfaces]
    sums = [
        (np.zeros_like(x), np.zeros_like(y), np.zeros_like(x), np.zeros_like(y), np.zeros_like(y))
        for _ in derivative_surfaces
    ]
    for i in range(-first.Nx, first.Nx + 1):
        for j in range(-first.Ny, first.Ny + 1):
            phase = first.q0 * i * x + first.p0 * j * y
            cos_phase = np.cos(phase)
            sin_phase = np.sin(phase)
            cos_plus_sin = cos_phase + sin_phase
            for surface, g in zip(height_surfaces, heights, strict=True):
                g += surface.Anm[i + surface.Nx, j + surface.Ny] * cos_plus_sin
            if not derivative_surfaces:
                continue
            cos_minus_sin = cos_phase - sin_phase
            for surface, (gx, gy, gxx, gyy, gxy) in zip(derivative_surfaces, sums, strict=True):
                a = surface.Anm[i + surface.Nx, j + surface.Ny]
                gx += a * surface.q0 * i * cos_minus_sin
                gy += a * surface.p0 * j * cos_minus_sin
                gxx -= a * surface.q0 ** 2 * i ** 2 * cos_plus_sin
                gyy -= a * surface.p0 ** 2 * j ** 2 * cos_plus_sin
                gxy -= a * surface.q0 * surface.p0 * i * j * cos_plus_sin
    return heights, sums


def _mode_phasors(angle: np.ndarray, n_modes: int) -> np.ndarray:
    """exp(1j * m * angle[k]) for m = -n_modes..n_modes, shape (len(angle), 2*n_modes+1)."""
    base = np.exp(1j * angle)[:, None]
    positive = np.cumprod(np.repeat(base, n_modes, axis=1), axis=1)
    return np.concatenate((np.conj(positive[:, ::-1]), np.ones_like(base), positive), axis=1)


class Fourier_Phasor_Evaluator:
    """Z, Zx and Zy of a Fourier_Series_Function at many points (x[k], y[k]).

    With a = q0*i*x and b = p0*j*y, each mode's term splits by angle addition:
    cos(a+b) + sin(a+b) = cos(a)*(cos(b) + sin(b)) + sin(a)*(cos(b) - sin(b)),
    so every point costs real matrix-product rows over the modes, with the
    cos/sin of all multiples of q0*x and p0*y from one complex exponential
    each. Agrees with Fourier_Series_Function to rounding.
    """

    def __init__(self, surface: Fourier_Series_Function) -> None:
        self.q0 = float(surface.q0)
        self.p0 = float(surface.p0)
        self.Nx = surface.Nx
        self.Ny = surface.Ny
        self.anm_t = np.ascontiguousarray(np.asarray(surface.Anm, dtype=float).T)
        self.qi = self.q0 * np.arange(-self.Nx, self.Nx + 1)
        self.pj = self.p0 * np.arange(-self.Ny, self.Ny + 1)

    def _parts(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """cos and sin of q0*i*x, and cos(b) + sin(b), cos(b) - sin(b) of b = p0*j*y, per point and mode."""
        ex = _mode_phasors(self.q0 * np.ravel(np.asarray(x, dtype=float)), self.Nx)
        ey = _mode_phasors(self.p0 * np.ravel(np.asarray(y, dtype=float)), self.Ny)
        return ex.real, ex.imag, ey.real + ey.imag, ey.real - ey.imag

    def Z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Z at points (x, y), in x's shape."""
        cos_a, sin_a, plus_b, minus_b = self._parts(x, y)
        z = np.einsum("ki,ki->k", cos_a, plus_b @ self.anm_t) + np.einsum("ki,ki->k", sin_a, minus_b @ self.anm_t)
        return z.reshape(np.shape(x))

    def gradient(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Zx, Zy) at points (x, y), in x's shape."""
        cos_a, sin_a, plus_b, minus_b = self._parts(x, y)
        u = plus_b @ self.anm_t
        v = minus_b @ self.anm_t
        zx = np.einsum("ki,ki->k", cos_a * self.qi, v) - np.einsum("ki,ki->k", sin_a * self.qi, u)
        zy = (
            np.einsum("ki,ki->k", cos_a, (minus_b * self.pj) @ self.anm_t)
            - np.einsum("ki,ki->k", sin_a, (plus_b * self.pj) @ self.anm_t)
        )
        shape = np.shape(x)
        return zx.reshape(shape), zy.reshape(shape)


class Fourier_Point_Evaluator:
    """Z, Zx and Zy of a Fourier_Series_Function at one (x, y) point, all modes evaluated in one array operation.

    Each mode's term uses the same operand dtypes and operation order as the
    matching Fourier_Series_Function method, and the terms are summed in
    order from 0.0 in the same (i, j) sequence, so float64 scalar inputs
    give bit-identical results. Returns Python floats.
    """

    def __init__(self, surface: Fourier_Series_Function) -> None:
        modes = [(i, j) for i in range(-surface.Nx, surface.Nx + 1) for j in range(-surface.Ny, surface.Ny + 1)]
        anm = [surface.Anm[i + surface.Nx, j + surface.Ny] for i, j in modes]
        # Built from scalar products so each factor keeps the dtype the per-mode loop gives it (q0 is float32 for a float32 box).
        self.q_i = np.array([surface.q0 * i for i, _ in modes])
        self.p_j = np.array([surface.p0 * j for _, j in modes])
        self.a = np.array(anm)
        self.a_x = np.array([a * surface.q0 * i for a, (i, _) in zip(anm, modes, strict=True)])
        self.a_y = np.array([a * surface.p0 * j for a, (_, j) in zip(anm, modes, strict=True)])

    def _phase(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.q_i * x + self.p_j * y

    def Z(self, x: np.ndarray, y: np.ndarray) -> float:
        phase = self._phase(x, y)
        # cumsum adds the terms one after another, as the per-mode loop does.
        return 0.0 + float(np.cumsum(self.a * (np.cos(phase) + np.sin(phase)))[-1])

    def Zx(self, x: np.ndarray, y: np.ndarray) -> float:
        phase = self._phase(x, y)
        return 0.0 + float(np.cumsum(self.a_x * (np.cos(phase) - np.sin(phase)))[-1])

    def Zy(self, x: np.ndarray, y: np.ndarray) -> float:
        phase = self._phase(x, y)
        return 0.0 + float(np.cumsum(self.a_y * (np.cos(phase) - np.sin(phase)))[-1])


def average_coefficients(coff1: np.ndarray, coff2: np.ndarray) -> np.ndarray:
    """Combine two leaflets' Anm coefficients into a middle-surface Anm."""
    return 0.5 * (coff1 + coff2)


if __name__ == "__main__":
    pass
