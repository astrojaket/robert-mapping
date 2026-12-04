"""Regression tests for compact posterior archives and curve reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from robert_mapping.config import ConfigError, mapping_config_from_dict
from robert_mapping.inference import run_fit
from robert_mapping.inference.numpyro_backend import NumpyroRun
from robert_mapping.inference.posterior import posterior_curve


def _config(tmp_path: Path, *, posterior_format: str | None, composition: str):
    time = np.linspace(55934.45, 55935.05, 24)
    np.save(tmp_path / "time.npy", time)
    np.save(tmp_path / "flux.npy", np.ones(time.size, dtype=float))
    np.save(tmp_path / "error.npy", np.full(time.size, 2.0e-3, dtype=float))
    output = {"directory": str(tmp_path / (posterior_format or "default"))}
    if posterior_format is not None:
        output["posterior_format"] = posterior_format
    return mapping_config_from_dict(
        {
            "project": {"name": "compact-posterior-test", "seed": 9},
            "data": {
                "time": str(tmp_path / "time.npy"),
                "flux": str(tmp_path / "flux.npy"),
                "flux_err": str(tmp_path / "error.npy"),
            },
            "map": {
                "representation": "pixels",
                "harmonic_degree": 1,
                "n_pixels": 6,
            },
            "model": {
                "noise_model": "ou",
                "fit_error_scale": True,
                "integrate_exposure": False,
            },
            "systematics": {
                "mode": "multiplicative" if composition != "additive" else "additive",
                "polynomial_order": 1,
                "exponential_ramp": True,
                "fit_ramp_rate": True,
                "multiplicative_composition": (
                    "linearized" if composition == "additive" else composition
                ),
            },
            "inference": {
                "sampler": "nuts",
                "chains": 2,
                "warmup": 1,
                "draws": 4,
                "progress_bar": False,
            },
            "compute": {
                "max_cpus": 2,
                "threads": 1,
                "quadrature_radial": 4,
                "quadrature_azimuth": 12,
            },
            "output": output,
        }
    )


def _deterministic_sampler(design, observed, sigma, **kwargs):
    """Return small, consistent samples without running NUTS."""

    del observed, sigma
    n_chains, n_draws = 2, 4
    n_samples = n_chains * n_draws
    n_time, n_pixels = design.shape
    sample_index = np.arange(n_samples, dtype=float)
    pixels = (
        1.0e-3
        + 1.0e-5 * sample_index[:, None]
        + 1.0e-6 * np.arange(n_pixels, dtype=float)[None, :]
    )
    nuisance = np.asarray(kwargs["systematics_design"], dtype=float)
    coefficients = np.column_stack(
        (
            1.0e-4 + sample_index * 1.0e-6,
            -2.0e-4 + sample_index * 2.0e-6,
        )
    )
    ramp_amplitude = 3.0e-4 + sample_index * 1.0e-5
    ramp_rate = 3.4 + sample_index * 0.03
    elapsed_days = np.asarray(kwargs["time_seconds"], dtype=float) / 86_400.0
    ramp_model = ramp_amplitude[:, None] * np.exp(
        -ramp_rate[:, None] * elapsed_days[None, :]
    )
    nuisance_model = coefficients @ nuisance.T + ramp_model
    stellar_flux = np.asarray(kwargs["stellar_flux"], dtype=float)
    astrophysical_flux = stellar_flux[None, :] + pixels @ np.asarray(design).T

    if kwargs["systematics_mode"] == "additive":
        flux = astrophysical_flux + nuisance_model
    elif kwargs["multiplicative_composition"] == "linearized":
        flux = astrophysical_flux * (1.0 + nuisance_model)
    else:
        # The two design columns are the shared offset/time factor. The
        # sampled ramp is a separate product factor in the backend.
        factor = (1.0 + coefficients @ nuisance.T) * (1.0 + ramp_model)
        nuisance_model = factor - 1.0
        flux = astrophysical_flux * factor

    error_scale = 0.9 + 0.025 * sample_index
    ou_amplitude = (20.0 + 2.0 * sample_index) * 1.0e-6
    ou_timescale = 500.0 + 20.0 * sample_index
    grouped = {
        "pixels": pixels.reshape(n_chains, n_draws, n_pixels),
        "flux": flux.reshape(n_chains, n_draws, n_time),
        "systematics_coefficients": coefficients.reshape(
            n_chains, n_draws, coefficients.shape[-1]
        ),
        "systematics_model": nuisance_model.reshape(n_chains, n_draws, n_time),
        "ramp_amplitude": ramp_amplitude.reshape(n_chains, n_draws),
        "ramp_rate_per_day": ramp_rate.reshape(n_chains, n_draws),
        "error_scale": error_scale.reshape(n_chains, n_draws),
        "ou_amplitude": ou_amplitude.reshape(n_chains, n_draws),
        "ou_timescale": ou_timescale.reshape(n_chains, n_draws),
    }
    return NumpyroRun(
        samples={
            "pixels": pixels,
            "flux": flux,
            "entropy": np.linspace(-0.4, -0.2, n_samples),
            "systematics_coefficients": coefficients,
            "systematics_model": nuisance_model,
            "ramp_amplitude": ramp_amplitude,
            "ramp_rate_per_day": ramp_rate,
            "error_scale": error_scale,
            "ou_amplitude": ou_amplitude,
            "ou_timescale": ou_timescale,
        },
        extra_fields={"diverging": np.zeros(n_samples, dtype=bool)},
        sampler=None,
        grouped_samples=grouped,
        chain_method="sequential",
    )


def test_posterior_format_defaults_to_full_and_rejects_unknown_values() -> None:
    assert mapping_config_from_dict({}).output.posterior_format == "full"
    with pytest.raises(ConfigError, match="output.posterior_format"):
        mapping_config_from_dict({"output": {"posterior_format": "minimal"}})


@pytest.mark.parametrize("composition", ["additive", "product"])
def test_compact_fit_reconstructs_curves_and_retains_samples(
    tmp_path: Path, monkeypatch, composition: str
) -> None:
    import importlib

    engine = importlib.import_module("robert_mapping.inference.run")
    monkeypatch.setattr(engine, "sample_positive_map", _deterministic_sampler)

    full_result = run_fit(
        _config(tmp_path, posterior_format="full", composition=composition)
    )
    compact_result = run_fit(
        _config(tmp_path, posterior_format="compact", composition=composition)
    )
    assert full_result.samples_path is not None
    assert compact_result.samples_path is not None

    with np.load(full_result.samples_path) as full, np.load(
        compact_result.samples_path
    ) as compact:
        full_flux = np.asarray(full["flux"])
        full_systematics = np.asarray(full["systematics_model"])
        np.testing.assert_allclose(posterior_curve(compact, "flux"), full_flux)
        np.testing.assert_allclose(
            posterior_curve(compact, "systematics_model"), full_systematics
        )

        for key in (
            "pixels",
            "harmonic_coefficients",
            "systematics_coefficients",
            "ramp_amplitude",
            "ramp_rate_per_day",
            "error_scale",
            "ou_amplitude",
            "ou_timescale",
            "pixels_by_chain",
            "harmonic_coefficients_by_chain",
            "systematics_coefficients_by_chain",
            "ramp_amplitude_by_chain",
            "ramp_rate_per_day_by_chain",
            "error_scale_by_chain",
            "ou_amplitude_by_chain",
            "ou_timescale_by_chain",
        ):
            np.testing.assert_array_equal(compact[key], full[key])

        assert "flux" not in compact.files
        assert "flux_by_chain" not in compact.files
        assert "systematics_model" not in compact.files
        assert "systematics_model_by_chain" not in compact.files
        assert compact["posterior_format"].item() == "compact"

    np.testing.assert_allclose(
        np.load(full_result.output_directory / "model_flux.npy"),
        np.load(compact_result.output_directory / "model_flux.npy"),
    )
    full_summary = json.loads(full_result.summary_path.read_text(encoding="utf-8"))
    compact_summary = json.loads(
        compact_result.summary_path.read_text(encoding="utf-8")
    )
    for key in (
        "coefficient_mean",
        "coefficient_standard_deviation",
        "harmonic_coefficient_mean",
        "harmonic_coefficient_standard_deviation",
        "systematics_coefficient_mean",
        "residual_rms",
        "chi_squared",
        "error_scale_mean",
        "ou_amplitude_mean",
        "ou_timescale_mean",
    ):
        assert compact_summary[key] == full_summary[key]


def test_posterior_reader_keeps_legacy_full_flux_and_allows_missing_systematics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy_samples.npz"
    legacy_flux = np.arange(12, dtype=float).reshape(3, 4)
    np.savez_compressed(path, pixels=np.ones((3, 6)), flux=legacy_flux)

    with np.load(path) as archive:
        np.testing.assert_array_equal(posterior_curve(archive, "flux"), legacy_flux)
        assert posterior_curve(archive, "systematics_model") is None
