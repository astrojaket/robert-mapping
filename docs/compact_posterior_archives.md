# Compact posterior archives

## Enable compact output

`output.posterior_format` controls the sample arrays in `samples.npz`. The
default is `full`, which keeps the saved posterior `flux` and
`systematics_model` arrays. Set it to `compact` to omit these per-sample curves
and their copies grouped by chain. A compact archive keeps the parameter and
noise draws, chain information, diagnostics, and the designs used to rebuild
the curves.

```yaml
output:
  directory: results/compact-fit
  posterior_format: compact
```

Use the usual `robert-mapping fit` and `robert-mapping report` commands with
that configuration. Choose a new output directory to preserve earlier fits.

## Read posterior curves

Use the reader helper to rebuild a curve from a compact archive:

```python
import numpy as np
from robert_mapping.inference.posterior import posterior_curve

with np.load("results/compact-fit/samples.npz", allow_pickle=False) as samples:
    flux_samples = posterior_curve(samples, "flux")
    systematics_samples = posterior_curve(samples, "systematics_model")
```

The helper returns curves with samples flattened across chains. It reads full
archives directly, so existing analysis code can use the same call for either
format. For an older archive that has no saved systematics curve,
`posterior_curve(samples, "systematics_model")` returns `None`. Curve
reconstruction supports a fitted ramp and product-composed multiplicative
systematics.

## WASP-121b benchmark

The MIRI/LRS degree-1 benchmark kept all 6,000 draws. The sample archive
decreased from 245 MiB to 1.2 MiB. The compact and full archives produced
identical map arrays and 19 pixel-identical report PNGs. The hotspot offset,
residual RMS, and benchmark map-minus-uniform BIC also matched. See the
[WASP-121b observation suite](wasp121b_observation_suite.md) for the fit
settings and the [benchmark instructions](../contrib/my_tools/README.md) to
run it on the `my_tools` data.
