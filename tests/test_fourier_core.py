"""Characterization tests for Fourier_Series_Function (representation + evaluation only),
evaluate_surfaces, Fourier_Phasor_Evaluator and Fourier_Point_Evaluator."""

from __future__ import annotations

import numpy as np
import pytest

from CALM.core.fourier_core import (
    DEFAULT_GRIDSIZE,
    Fourier_Phasor_Evaluator,
    Fourier_Point_Evaluator,
    Fourier_Series_Function,
    average_coefficients,
    evaluate_surfaces,
    get_fourier_modes,
    resolve_build_gridsize,
)


def make_surface(
    Nx: int = 2, Ny: int = 2, Lx: float = 100.0, Ly: float = 80.0, seed: int = 0
) -> Fourier_Series_Function:
    rng = np.random.default_rng(seed)
    f = Fourier_Series_Function(Lx, Ly, Nx, Ny)
    f.setAnm(rng.uniform(-1.0, 1.0, size=f.Anm.shape))
    return f


def test_zero_coefficients_give_zero_surface() -> None:
    f = Fourier_Series_Function(Lx=50.0, Ly=50.0, Nx=2, Ny=2)
    x = np.linspace(0, 50, 7)
    y = np.linspace(0, 50, 7)
    X, Y = np.meshgrid(x, y)
    assert np.allclose(f.Z(X, Y), 0.0)


def test_constant_mode_is_constant() -> None:
    f = Fourier_Series_Function(Lx=50.0, Ly=50.0, Nx=1, Ny=1)
    f.Anm[f.Nx, f.Ny] = 3.5  # i=j=0 term: cos(0)+sin(0) == 1
    x = np.linspace(0, 50, 5)
    y = np.linspace(0, 50, 5)
    X, Y = np.meshgrid(x, y)
    assert np.allclose(f.Z(X, Y), 3.5)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_first_derivatives_match_finite_difference(seed: int) -> None:
    f = make_surface(seed=seed)
    rng = np.random.default_rng(seed + 100)
    x = rng.uniform(5, f.Lx - 5, size=6)
    y = rng.uniform(5, f.Ly - 5, size=6)
    h = 1e-4

    zx_fd = (f.Z(x + h, y) - f.Z(x - h, y)) / (2 * h)
    zy_fd = (f.Z(x, y + h) - f.Z(x, y - h)) / (2 * h)

    assert np.allclose(f.Zx(x, y), zx_fd, atol=1e-4, rtol=1e-4)
    assert np.allclose(f.Zy(x, y), zy_fd, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_second_derivatives_match_finite_difference(seed: int) -> None:
    f = make_surface(seed=seed)
    rng = np.random.default_rng(seed + 200)
    x = rng.uniform(5, f.Lx - 5, size=6)
    y = rng.uniform(5, f.Ly - 5, size=6)
    h = 1e-4

    zxx_fd = (f.Zx(x + h, y) - f.Zx(x - h, y)) / (2 * h)
    zyy_fd = (f.Zy(x, y + h) - f.Zy(x, y - h)) / (2 * h)
    zxy_fd = (f.Zx(x, y + h) - f.Zx(x, y - h)) / (2 * h)

    assert np.allclose(f.Zxx(x, y), zxx_fd, atol=1e-3, rtol=1e-3)
    assert np.allclose(f.Zyy(x, y), zyy_fd, atol=1e-3, rtol=1e-3)
    assert np.allclose(f.Zxy(x, y), zxy_fd, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    ("Lx", "Ly", "Nx", "Ny"),
    [(np.float32(195.21103), np.float32(195.21103), 3, 3), (np.float32(180.5), np.float32(201.25), 9, 7), (150.0, 160.0, 4, 6)],
)
def test_point_evaluator_matches_fourier_series_function_bit_for_bit(Lx: float, Ly: float, Nx: int, Ny: int) -> None:
    # float32 Lx/Ly gives a float32 q0, the case a box from MDAnalysis produces.
    rng = np.random.default_rng(Nx * 10 + Ny)
    f = Fourier_Series_Function(Lx, Ly, Nx, Ny)
    f.setAnm(rng.normal(0.0, 2.0, size=f.Anm.shape))
    point = Fourier_Point_Evaluator(f)

    for x, y in rng.uniform(-20.0, 220.0, size=(200, 2)):
        xa, ya = np.asarray(float(x)), np.asarray(float(y))
        assert point.Z(xa, ya) == float(f.Z(xa, ya))
        assert point.Zx(xa, ya) == float(f.Zx(xa, ya))
        assert point.Zy(xa, ya) == float(f.Zy(xa, ya))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_derivatives_match_the_five_separate_methods_bit_for_bit(dtype: type) -> None:
    rng = np.random.default_rng(11)
    f = Fourier_Series_Function(dtype(150.0), dtype(130.0), 4, 3)
    f.setAnm(rng.normal(0.0, 3.0, size=f.Anm.shape).astype(dtype))
    X = rng.uniform(0.0, 150.0, size=(20, 20)).astype(dtype)
    Y = rng.uniform(0.0, 130.0, size=(20, 20)).astype(dtype)

    combined = f.derivatives(X, Y)
    separate = (f.Zx(X, Y), f.Zy(X, Y), f.Zxx(X, Y), f.Zyy(X, Y), f.Zxy(X, Y))

    for got, expected in zip(combined, separate, strict=True):
        assert got.dtype == expected.dtype
        assert np.array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("n_heights", "n_derivatives"), [(2, 3), (2, 0), (0, 3)])
def test_evaluate_surfaces_matches_z_and_derivatives_bit_for_bit(
    dtype: type, n_heights: int, n_derivatives: int
) -> None:
    # Three surfaces of one box, as analyze's upper, lower and middle surfaces are.
    rng = np.random.default_rng(5)
    surfaces = []
    for _ in range(3):
        f = Fourier_Series_Function(dtype(150.0), dtype(130.0), 4, 3)
        f.setAnm(rng.normal(0.0, 3.0, size=f.Anm.shape))
        surfaces.append(f)
    X = rng.uniform(0.0, 150.0, size=(20, 20)).astype(dtype)
    Y = rng.uniform(0.0, 130.0, size=(20, 20)).astype(dtype)

    heights, derivatives = evaluate_surfaces(surfaces[:n_heights], surfaces[:n_derivatives], X, Y)

    assert len(heights) == n_heights
    assert len(derivatives) == n_derivatives
    for surface, got in zip(surfaces, heights, strict=False):
        expected = surface.Z(X, Y)
        assert got.dtype == expected.dtype
        assert got.tobytes() == expected.tobytes()
    for surface, got_five in zip(surfaces, derivatives, strict=False):
        for got, expected in zip(got_five, surface.derivatives(X, Y), strict=True):
            assert got.dtype == expected.dtype
            assert got.tobytes() == expected.tobytes()


@pytest.mark.parametrize(("Nx", "Ny"), [(1, 1), (3, 2), (15, 12)])
def test_phasor_evaluator_agrees_with_fourier_series_function(Nx: int, Ny: int) -> None:
    rng = np.random.default_rng(Nx)
    f = Fourier_Series_Function(312.5, 287.25, Nx, Ny)
    f.setAnm(rng.normal(0.0, 2.0, size=f.Anm.shape))
    X = rng.uniform(-100.0, 400.0, size=(30, 20))
    Y = rng.uniform(-100.0, 400.0, size=(30, 20))
    phasor = Fourier_Phasor_Evaluator(f)

    zx, zy = phasor.gradient(X, Y)

    assert phasor.Z(X, Y).shape == X.shape
    assert np.allclose(phasor.Z(X, Y), f.Z(X, Y), rtol=0.0, atol=1e-10)
    assert np.allclose(zx, f.Zx(X, Y), rtol=0.0, atol=1e-10)
    assert np.allclose(zy, f.Zy(X, Y), rtol=0.0, atol=1e-10)


def test_phasor_evaluator_is_periodic_in_the_box() -> None:
    rng = np.random.default_rng(4)
    f = Fourier_Series_Function(np.float32(195.21103), np.float32(180.5), 9, 7)
    f.setAnm(rng.normal(0.0, 2.0, size=f.Anm.shape))
    phasor = Fourier_Phasor_Evaluator(f)
    x = rng.uniform(0.0, 195.0, size=500)
    y = rng.uniform(0.0, 180.0, size=500)
    Lx, Ly = 2 * np.pi / phasor.q0, 2 * np.pi / phasor.p0

    assert np.allclose(phasor.Z(x + Lx, y - 2 * Ly), phasor.Z(x, y), rtol=0.0, atol=1e-9)
    for shifted, unshifted in zip(phasor.gradient(x - 3 * Lx, y + Ly), phasor.gradient(x, y), strict=True):
        assert np.allclose(shifted, unshifted, rtol=0.0, atol=1e-9)


def test_average_coefficients() -> None:
    a = np.ones((5, 5))
    b = np.zeros((5, 5))
    assert np.allclose(average_coefficients(a, b), 0.5)


def test_get_fourier_modes_records_diagnostic_when_lambda_too_large() -> None:
    diagnostics: list = []
    Nx, Ny = get_fourier_modes([50.0, 50.0], lambda_x=100.0, lambda_y=100.0, diagnostics=diagnostics)
    assert (Nx, Ny) == (1, 1)
    levels = {level for level, _ in diagnostics}
    assert levels == {"warning"}
    assert any("Nx" in message for _, message in diagnostics)
    assert any("Ny" in message for _, message in diagnostics)


def test_get_fourier_modes_silent_when_lambda_fits() -> None:
    diagnostics: list = []
    Nx, Ny = get_fourier_modes([500.0, 500.0], lambda_x=10.0, lambda_y=10.0, diagnostics=diagnostics)
    assert Nx > 1 and Ny > 1
    assert diagnostics == []


def test_resolve_build_gridsize_leaves_an_explicit_value_untouched() -> None:
    # Even one that's numerically below the Nyquist minimum - an explicit
    # choice is never second-guessed, only "not given" gets a default.
    assert resolve_build_gridsize(42, Nx=100, Ny=100) == 42


def test_resolve_build_gridsize_defaults_to_the_floor_when_nx_ny_are_small() -> None:
    assert resolve_build_gridsize(None, Nx=3, Ny=3) == DEFAULT_GRIDSIZE


def test_resolve_build_gridsize_raises_the_default_for_a_fine_fit() -> None:
    # Nx=60 needs gridsize >= 120 (Nyquist, 2 points per shortest
    # wavelength) to avoid aliasing the fit's own finest mode - well above
    # DEFAULT_GRIDSIZE.
    assert resolve_build_gridsize(None, Nx=60, Ny=3) == 120
    assert resolve_build_gridsize(None, Nx=3, Ny=60) == 120


def test_resolve_build_gridsize_uses_the_larger_of_nx_ny() -> None:
    assert resolve_build_gridsize(None, Nx=70, Ny=10) == resolve_build_gridsize(None, Nx=70, Ny=70)
