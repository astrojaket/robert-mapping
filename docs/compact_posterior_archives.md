# Compact posterior archives

`output.posterior_format` controls the sample arrays in `samples.npz`. The
default is `full`, which keeps the saved posterior `flux` and
`systematics_model` arrays. Set it to `compact` to omit these per-sample curves
while keeping parameter samples, chain arrays, diagnostics, and fitted noise
samples.

```yaml
output:
  directory: results/compact-fit
  posterior_format: compact
```

Use the reader helper to rebuild a curve from a compact archive:

```python
import numpy as np
from robert_mapping.inference.posterior import posterior_curve

with np.load("results/compact-fit/samples.npz") as samples:
    flux_samples = posterior_curve(samples, "flux")
    systematics_samples = posterior_curve(samples, "systematics_model")
```

The helper returns curves with samples flattened across chains. It reads full
archives directly, so existing analysis code can use the same call for either
format. For an older archive that has no saved systematics curve,
`posterior_curve(samples, "systematics_model")` returns `None`. Compact
archives store the map and systematics designs needed to rebuild curves,
including a fitted ramp and product-composed multiplicative systematics.
