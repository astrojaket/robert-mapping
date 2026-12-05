# WASP-121b `my_tools` audit fixes

This patch updates the December 2026 `my_tools` source for the WASP-121b MIRI/LRS eclipse. It applies to the separate `my_tools` folder. Keep the broadband table and the existing fit results with your copy.

## Apply the patch

Set `ROBERT_REPO` to this ROBERT Mapping checkout and `MY_TOOLS_DIR` to the folder named `my_tools`. Keep a copy of that folder before you apply the patch.

```bash
git -C "$MY_TOOLS_DIR" apply --check "$ROBERT_REPO/contrib/my_tools/audit-fixes.patch"
git -C "$MY_TOOLS_DIR" apply "$ROBERT_REPO/contrib/my_tools/audit-fixes.patch"
```

Run the second command when the first command succeeds. A check failure means the source differs from the copy used in the audit.

## Reproduce the benchmark

Use the ROBERT Mapping environment. Run the degree-1 map and uniform control on the original broadband flux and uncertainties. The command reads the `my_tools` table in `files/data/WASP121b/MIRI_LRS/MIRI_LRS_broadband.txt` by default. You can give a different path with `--table`.

```bash
export PYTHONPATH="$ROBERT_REPO/src:$(dirname "$MY_TOOLS_DIR")"
python -m my_tools.wasp121b_benchmark \
  --repository "$ROBERT_REPO" \
  --output "$PWD/wasp121b-benchmark-rerun"
```

The command uses the existing ROBERT benchmark recipes for the exposure integration, orbit, baseline, ramp, detector error scale and priors. It writes the fresh fits and the production report to a new directory. See the reference statistics in the [WASP-121b observation suite](../../docs/wasp121b_observation_suite.md).

The verification used 1,712 measurements. The fresh degree-1 and uniform posterior archives match the archived files byte for byte. The eclipse and dayside map PNGs match pixel for pixel. The hotspot is 7.60° east with a central 68% interval of 3.49° to 12.18°. The map and uniform residual RMS values are 354.11 and 357.38 ppm, respectively. The benchmark map-minus-uniform ΔBIC is −9.08.

## Changes to the native fits

- The MIRI recipes average four samples over 13.359 seconds with the 24 × 96 benchmark quadrature. The corrected- and original-flux recipes start with a degree-1 pixel map and a uniform control. The mapping-signal and cross-validation recipes still support exploratory model comparisons.
- The native exponential `r1` is a positive time constant in days. The reference rate of 27.3 per day corresponds to about 0.03663 days. The benchmark command uses the full rate prior in the ROBERT recipe.
- Map reports use disk-equivalent contrast, posterior percentiles, and the dayside longitude profile weighted by the square of the cosine of latitude. They report rendered map positivity and leave the hotspot undefined for uniform emission.
- Fixed geometry uses per-fit settings. A fitted stellar radius enters the light-delay calculation. Checkpoint reuse requires matching fit inputs, model settings and code. Harmonic-only sessions can start without the spreadsheet dependency.

To run the native original-flux workflow and its fit reports, use the same environment and run:

```bash
python -m my_tools.main fits "$MY_TOOLS_DIR/files/w121b_fits_uncorrected.yml"
```

The native checks include a short degree-1 fit and uniform control through the report entry point. A separate replay sent 25 archived posterior draws from each benchmark model through the native eclipse and ramp calculations. The largest difference in relative flux was below 5 × 10⁻¹⁶.

Run the focused checkpoint, ramp and import checks in the same environment:

```bash
python -m pytest "$MY_TOOLS_DIR/tests/test_checkpoint_identity.py"
```
