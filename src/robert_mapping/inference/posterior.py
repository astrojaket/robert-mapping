"""Read and write sampled posterior archives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


_COMPACT_VERSION = 1
_CURVE_KEYS = {"flux", "systematics_model"}
_OMITTED_KEYS = {
    "flux",
    "flux_by_chain",
    "systematics_model",
    "systematics_model_by_chain",
}


def save_samples_archive(
    path: str | Path,
    samples: Mapping[str, ArrayLike],
    *,
    posterior_format: str,
    map_design: ArrayLike,
    stellar_flux: ArrayLike,
    systematics_design: ArrayLike,
    map_sample_key: str,
    systematics_mode: str,
    multiplicative_composition: str,
    systematics_names: tuple[str, ...] | list[str],
    systematics_model_present: bool,
    systematics_in_flux: bool | None = None,
    backend: str,
    ramp_elapsed_days: ArrayLike | None = None,
    fitted_ramp_rate: bool = False,
    sampler_dtype: Any | None = None,
) -> None:
    """Write full samples or a compact archive with a reconstruction design."""

    mode = str(posterior_format).lower()
    if mode not in {"full", "compact"}:
        raise ValueError("posterior_format must be full or compact")
    payload = {name: np.asarray(value) for name, value in samples.items()}
    if mode == "full":
        np.savez_compressed(path, **payload)
        return

    for name in _OMITTED_KEYS:
        payload.pop(name, None)
    if map_sample_key not in payload:
        raise ValueError(
            f"compact posterior map sample key {map_sample_key!r} is missing"
        )
    map_samples = np.asarray(payload[map_sample_key])
    if map_samples.ndim != 2:
        raise ValueError("compact posterior map samples must be a two-dimensional array")
    dtype = np.dtype(map_samples.dtype if sampler_dtype is None else sampler_dtype)
    payload[map_sample_key] = map_samples.astype(dtype, copy=False)
    map_samples = np.asarray(payload[map_sample_key])
    design = np.asarray(map_design, dtype=dtype)
    star = np.asarray(stellar_flux, dtype=dtype)
    nuisance = np.asarray(systematics_design, dtype=dtype)
    if design.ndim != 2 or design.shape[1] != map_samples.shape[1]:
        raise ValueError("compact posterior map design does not match map samples")
    if star.shape != (design.shape[0],):
        raise ValueError("compact posterior stellar flux does not match the design")
    if nuisance.ndim != 2 or nuisance.shape[0] != design.shape[0]:
        raise ValueError("compact posterior systematics design has an invalid shape")
    if len(systematics_names) != nuisance.shape[1]:
        raise ValueError("compact posterior systematics names do not match the design")

    metadata: dict[str, Any] = {
        "format": "robert_mapping.posterior.compact",
        "version": _COMPACT_VERSION,
        "backend": str(backend),
        "map_sample_key": str(map_sample_key),
        "systematics_coefficient_key": "systematics_coefficients",
        "systematics_model_present": bool(systematics_model_present),
        "systematics_in_flux": bool(
            systematics_model_present
            if systematics_in_flux is None
            else systematics_in_flux
        ),
        "systematics_mode": str(systematics_mode),
        "multiplicative_composition": str(multiplicative_composition),
        "systematics_names": [str(name) for name in systematics_names],
        "fitted_ramp_rate": bool(fitted_ramp_rate),
        "sampler_dtype": np.dtype(dtype).name,
    }
    payload["posterior_format"] = np.asarray("compact")
    payload["posterior_format_version"] = np.asarray(_COMPACT_VERSION, dtype=np.int16)
    payload["posterior_metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
    payload["posterior_map_design"] = design
    payload["posterior_stellar_flux"] = star
    payload["posterior_systematics_design"] = nuisance
    if fitted_ramp_rate:
        if ramp_elapsed_days is None:
            raise ValueError("compact posterior ramp times are required for a fitted ramp")
        elapsed = np.asarray(ramp_elapsed_days, dtype=dtype)
        if elapsed.shape != star.shape:
            raise ValueError("compact posterior ramp times do not match the design")
        payload["posterior_ramp_elapsed_days"] = elapsed

    np.savez_compressed(path, **payload)


def posterior_curve(archive: Any, key: str) -> NDArray[Any] | None:
    """Return flat ``flux`` or ``systematics_model`` draws from an archive.

    Full archives and historical archives return their stored arrays. Compact
    archives rebuild each curve from the exact fixed design and sampled
    coefficients. A missing legacy ``systematics_model`` returns ``None``.
    """

    if key not in _CURVE_KEYS:
        raise ValueError("key must be 'flux' or 'systematics_model'")
    if "posterior_format" not in archive:
        return np.asarray(archive[key]) if key in archive else None

    format_name = _scalar_text(archive["posterior_format"], "posterior_format")
    if format_name != "compact":
        raise ValueError(f"unsupported posterior archive format {format_name!r}")
    for name in (
        "posterior_format_version",
        "posterior_metadata",
        "posterior_map_design",
        "posterior_stellar_flux",
        "posterior_systematics_design",
    ):
        if name not in archive:
            raise ValueError(f"compact posterior archive is missing {name}")
    version = _scalar_int(archive["posterior_format_version"], "posterior_format_version")
    if version != _COMPACT_VERSION:
        raise ValueError(f"unsupported compact posterior version {version}")
    metadata = _metadata(archive["posterior_metadata"])
    if metadata.get("format") != "robert_mapping.posterior.compact":
        raise ValueError("compact posterior metadata has an unsupported format")
    if metadata.get("version") != version:
        raise ValueError("compact posterior metadata version does not match its header")
    backend = metadata.get("backend")
    mode = metadata.get("systematics_mode")
    composition = metadata.get("multiplicative_composition")
    fitted_ramp = metadata.get("fitted_ramp_rate")
    names = metadata.get("systematics_names")
    if backend not in {"positive_map", "direct_harmonics"}:
        raise ValueError("compact posterior metadata has an invalid backend")
    if mode not in {"additive", "multiplicative"}:
        raise ValueError("compact posterior metadata has an invalid systematics mode")
    if composition not in {"linearized", "product"}:
        raise ValueError("compact posterior metadata has an invalid composition")
    if backend == "direct_harmonics" and (
        composition != "linearized" or fitted_ramp
    ):
        raise ValueError("direct-harmonic compact metadata has unsupported systematics settings")
    if not isinstance(fitted_ramp, bool):
        raise ValueError("compact posterior fitted-ramp flag is invalid")
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError("compact posterior systematics names are invalid")
    forbidden = sorted(name for name in _OMITTED_KEYS if name in archive)
    if forbidden:
        raise ValueError(
            "compact posterior archive contains omitted curve arrays: "
            + ", ".join(forbidden)
        )

    map_sample_key = metadata.get("map_sample_key")
    if not isinstance(map_sample_key, str) or map_sample_key not in archive:
        raise ValueError("compact posterior map samples are missing")
    map_samples = np.asarray(archive[map_sample_key])
    map_design = np.asarray(archive["posterior_map_design"])
    stellar_flux = np.asarray(archive["posterior_stellar_flux"])
    systematics_design = np.asarray(archive["posterior_systematics_design"])
    if map_samples.ndim != 2 or map_samples.shape[0] == 0:
        raise ValueError("compact posterior map samples have an invalid shape")
    if map_design.ndim != 2 or map_design.shape[1] != map_samples.shape[1]:
        raise ValueError("compact posterior map design does not match map samples")
    if stellar_flux.shape != (map_design.shape[0],):
        raise ValueError("compact posterior stellar flux does not match its design")
    if systematics_design.ndim != 2 or systematics_design.shape[0] != map_design.shape[0]:
        raise ValueError("compact posterior systematics design has an invalid shape")
    if len(names) != systematics_design.shape[1]:
        raise ValueError("compact posterior systematics names do not match its design")
    sampler_dtype = metadata.get("sampler_dtype")
    if not isinstance(sampler_dtype, str) or sampler_dtype not in {"float32", "float64"}:
        raise ValueError("compact posterior sampler dtype is invalid")
    if any(
        values.dtype.name != sampler_dtype
        for values in (map_samples, map_design, stellar_flux, systematics_design)
    ):
        raise ValueError("compact posterior sampler dtype does not match its arrays")
    if not all(
        np.all(np.isfinite(values))
        for values in (map_samples, map_design, stellar_flux, systematics_design)
    ):
        raise ValueError("compact posterior design and map samples must be finite")

    model_present = metadata.get("systematics_model_present")
    if not isinstance(model_present, bool):
        raise ValueError("compact posterior metadata must state systematics_model presence")
    systematics_in_flux = metadata.get("systematics_in_flux")
    if not isinstance(systematics_in_flux, bool):
        raise ValueError("compact posterior metadata must state whether systematics affect flux")
    if model_present and not systematics_in_flux:
        raise ValueError("compact posterior systematics curve is not part of the flux model")
    if key == "systematics_model" and not model_present:
        return None
    systematics = None
    if model_present or (key == "flux" and systematics_in_flux):
        systematics = _compact_systematics_model(
            archive,
            metadata,
            systematics_design,
            map_samples.shape[0],
        )
    if key == "systematics_model":
        return systematics

    model_flux = stellar_flux[None, :] + map_samples @ map_design.T
    if not systematics_in_flux:
        return model_flux
    systematics_mode = metadata.get("systematics_mode")
    if systematics_mode == "additive":
        return model_flux + systematics
    if systematics_mode == "multiplicative":
        return model_flux * (1.0 + systematics)
    raise ValueError("compact posterior metadata has an invalid systematics mode")


def _compact_systematics_model(
    archive: Any,
    metadata: Mapping[str, Any],
    design: NDArray[Any],
    n_draws: int,
) -> NDArray[Any]:
    """Rebuild the nuisance curve using the selected sampler backend's rules."""

    coefficient_key = metadata.get("systematics_coefficient_key")
    if not isinstance(coefficient_key, str):
        raise ValueError("compact posterior systematics coefficient key is invalid")
    if coefficient_key in archive:
        coefficients = np.asarray(archive[coefficient_key], dtype=design.dtype)
        if coefficients.ndim != 2 or coefficients.shape != (n_draws, design.shape[1]):
            raise ValueError("compact posterior systematics samples have an invalid shape")
        nuisance = coefficients @ design.T
    elif design.shape[1] == 0:
        dtype = design.dtype
        nuisance = np.zeros((n_draws, design.shape[0]), dtype=dtype)
    else:
        raise ValueError("compact posterior systematics coefficients are missing")

    fitted_ramp = metadata.get("fitted_ramp_rate")
    if not isinstance(fitted_ramp, bool):
        raise ValueError("compact posterior fitted-ramp flag is invalid")
    if fitted_ramp:
        elapsed = np.asarray(archive["posterior_ramp_elapsed_days"])
        amplitude = np.asarray(archive["ramp_amplitude"], dtype=design.dtype)
        rate = np.asarray(archive["ramp_rate_per_day"], dtype=design.dtype)
        if elapsed.shape != (design.shape[0],):
            raise ValueError("compact posterior ramp times have an invalid shape")
        if amplitude.shape != (n_draws,) or rate.shape != (n_draws,):
            raise ValueError("compact posterior ramp samples have an invalid shape")
        ramp = amplitude[:, None] * np.exp(-rate[:, None] * elapsed[None, :])
    else:
        ramp = None

    backend = metadata.get("backend")
    mode = metadata.get("systematics_mode")
    composition = metadata.get("multiplicative_composition")
    if backend == "positive_map" and mode == "multiplicative" and composition == "product":
        names = metadata.get("systematics_names")
        coefficients = (
            np.asarray(archive[coefficient_key], dtype=design.dtype)
            if coefficient_key in archive
            else np.empty((n_draws, 0), dtype=design.dtype)
        )
        if not isinstance(names, list) or len(names) != design.shape[1]:
            raise ValueError("compact posterior product groups do not match systematics design")
        groups: dict[int, list[int]] = {}
        next_group = 1
        for index, name in enumerate(names):
            if not isinstance(name, str):
                raise ValueError("compact posterior systematics names must be text")
            if name.startswith("offset") or name.startswith("time"):
                group_id = 0
            else:
                group_id = next_group
                next_group += 1
            groups.setdefault(group_id, []).append(index)
        factor = np.ones((n_draws, design.shape[0]), dtype=design.dtype)
        for group_id in sorted(groups):
            indices = groups[group_id]
            group_model = coefficients[:, indices] @ design[:, indices].T
            factor *= 1.0 + group_model
        if ramp is not None:
            factor *= 1.0 + ramp
        return factor - 1.0

    if ramp is not None:
        nuisance = nuisance + ramp
    return nuisance


def _metadata(value: ArrayLike) -> dict[str, Any]:
    text = _scalar_text(value, "posterior_metadata")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("compact posterior metadata is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("compact posterior metadata must be a JSON object")
    return parsed


def _scalar_text(value: ArrayLike, name: str) -> str:
    array = np.asarray(value)
    if array.ndim != 0:
        raise ValueError(f"compact posterior {name} must be scalar")
    item = array.item()
    if isinstance(item, bytes):
        item = item.decode("utf-8")
    if not isinstance(item, str):
        raise ValueError(f"compact posterior {name} must be text")
    return item


def _scalar_int(value: ArrayLike, name: str) -> int:
    array = np.asarray(value)
    if array.ndim != 0 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"compact posterior {name} must be an integer scalar")
    return int(array.item())


__all__ = ["posterior_curve", "save_samples_archive"]
