# Geological surfaces and image events

The five selected controls (candidates 0001–0005, one per family) repeat migration with true Vp and unchanged constant density of 1,800 kg/m³. They isolate velocity from density. These are selected examples, not release-wide accuracy estimates.

## Migration velocity and borehole observations

The v1.0 metadata field `regional_basis` records the regional motivation for choosing a smooth, increasing migration velocity. The generator samples the intercept, gradient and curvature independently of the porosity and saturation fields used to compute reference velocity. Neither velocity prescription was fitted jointly to the borehole data. Across the loss-mask cells of the 800 IID training realizations, the mean migration and reference velocities are 1,911.97 and 1,721.64 m/s, respectively.

Supplementary Figure S2 compares both prescriptions with sonic logs from Holes 994D, 995B and 997B and with VSP velocities from 994D and 995B. The nominal 997B VSP file was excluded because its internal header identifies 995B. The smooth trend exceeds much of the shallow sonic record and misses the deeper VSP velocity decrease. The synthetic background is slower than parts of the sonic record at 300–500 m below the seafloor.

## Rebuild Figures S2 and S3

Extract the supporting files and training pairs from [NGH-Seis](https://doi.org/10.57760/sciencedb.013j7) into one release root. Obtain `ar55.3504.ew0008.3d.3dmigration.segy` from the [EW0008 data record](https://doi.org/10.1594/IEDA/500090). The [source manifest](../metadata/field_comparison_sources.json) lists the original filenames, identifiers and SHA-256 checksums, with individual download URLs for the ODP files.

```bash
python scripts/plot_field_comparisons.py --figure S2 --release DATA --logs outputs/odp
python scripts/plot_field_comparisons.py --figure S3 --release DATA --segy PATH/ar55.3504.ew0008.3d.3dmigration.segy
```

S2 downloads missing ODP files, verifies their hashes and the 1,000 training pairs, and pools the 95 physical traces by seafloor-relative depth. The envelopes give the 5th and 95th percentiles for background (Sh < 0.01) and hydrate-bearing cells (Sh ≥ 0.01), both with Sg < 0.003. Sonic VP2 is converted from km/s to m/s. VSP velocities are read in m/s at their reported depths.

S3 uses all 95 traces of crossline 650 in inline order 1–95. On each trace the seafloor pick is the maximum of the Hilbert envelope in the 2,550–3,400 m search window, smoothed laterally with a nine-trace median filter and a Gaussian filter (σ = 3 traces). The 512-sample display begins 64 samples above the pick at 3 m spacing. The field tile is scaled by its absolute-amplitude 99.5th percentile and clipped to [−1, 1]. The synthetic panel uses the released display field `input_rtm_display_only[:, :95]` for candidate 0017.

Both commands write PNG and PDF figures and the plotted numerical data under `outputs/field_comparisons/`. S3 also saves the 95 seafloor picks in metres.

## Definitions

- **Geometric BSR:** archived `bsr_m - seafloor_m`. This prescribed reference need not be a material discontinuity or an observable BSR. Hydrate/gas coexistence and leakage prevent equating it with every reservoir edge.
- **Gas top:** shallowest linearly interpolated `Sg = 0.003` crossing. It is an operational saturation contour, not automatically an acoustic interface. Missing crossings remain missing; this does not imply strictly zero gas. The script also records support and threshold sensitivity.
- **Deep surfaces:** two constant depositional-coordinate surfaces selected from separated peaks of the median absolute log-impedance derivative at 750–1,120 m below seafloor. Selection uses geology before image inspection. These are stratigraphic markers in a continuous stochastic model, not named sharp lithological boundaries. Generator reconstruction must match frozen Vp, density, seafloor, BSR and lithology exactly.

## Association and limitations

The measured quantity is the depth of an image-envelope energy peak relative to a geological surface. No correlation-window shift is used as a boundary pick. Gates require a 30 m log-impedance contrast of at least 0.015, a distinct true-Vp event within one quarter wavelength, and a dominant released-image peak in a symmetric ±180 m search. A 1D vertical-time estimate is used only to reject inconsistent candidates (quarter wavelength plus 20 m buffer); it is never substituted for a measured position. At least three neighbouring candidates and lateral residual consistency are required. All failures and intermediate values remain in CSV.

These operational gates do not prove unique event identity. Accepted points are **provisional interface–event associations**; offsets include finite bandwidth, gradient point-spread response and constant-density mismatch. Quarter wavelength and 3 m sampling limit interpretation. Trace percentiles describe a spatially correlated selected subset, not confidence intervals. Changing dominance from 1.5 to 1.25/2.0 and buffer from 20 m to 0/40 m is documented separately; this is association-rule sensitivity, not additional migration experiments.

| Family | Geometric BSR | Gas top | Deep surface 1 | Deep surface 2 |
|---|---:|---:|---:|---:|
| Diffuse | unresolved | unresolved | unresolved | unresolved |
| Lenses | unresolved | unresolved | unresolved | unresolved |
| Patchy | +20.9 m (12/95) | +25.2 m (9/24) | +81.0 m (74/95) | +108.8 m (66/95) |
| Chimney | +27.8 m (47/95) | +31.1 m (48/95) | unresolved | unresolved |
| Anticline | unresolved | unresolved | unresolved | +57.2 m (82/95) |

Values are median released-event offsets below defined surfaces; denominators count traces with that surface, not all 1,000 realizations. For patchy gas top, 71/95 traces have no crossing at the declared threshold. Weak contrast, competing events, kinematic inconsistency and inadequate lateral support cause unresolved ties. An unresolved tie does not establish absence of a physical reflector.

## Reproduce the diagnostic

Download and SHA-256 verify the logical archive from the [versioned release](https://github.com/leijun9901/NGH-Seis/releases/tag/v1.0.0), then extract it and run the diagnostic. Small transport parts are joined automatically; both part and complete-file hashes are checked:

```bash
python scripts/fetch_release_asset.py --manifest metadata/interface_asset.json \
  --output outputs/NGH-Seis_v1.0_interface_validation.zip
```

```bash
python scripts/validate_imaging_horizons.py \
  --release /path/to/extracted/release \
  --controls /path/to/extracted/controls \
  --output outputs/interface_validation --plot
```

The package includes byte-identical geology/pair source files, five derived migration controls, a file manifest, reference CSV/JSON and vector figures. Use the public default geology configuration. Generating new migration controls requires the acquisition/processing pipeline and a suitable GPU; this command recomputes geology, associations and plots from the supplied controls.

To regenerate all controls from the complete extracted dataset, use `python scripts/run_imaging_controls.py --release /path/to/NGH-Seis_v1.0 --output outputs/imaging_controls`. This additionally repeats two smooth-model checks and the declared direct-wave-mute sensitivity test; outputs must remain outside the frozen release.
