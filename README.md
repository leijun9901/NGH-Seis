# NGH-Seis v1.0

NGH-Seis contains 1,000 synthetic marine seismic realizations across five geological families. Each links hydrate and free-gas saturation, acoustic properties, shot gathers and a migrated image. The full dataset is available from [Science Data Bank](https://doi.org/10.57760/sciencedb.013j7) (CC BY 4.0). Code and reference weights are distributed under the MIT license.

## Reproduce the manuscript

```bash
pip install -r requirements.txt
python scripts/reproduce_manuscript.py --device cpu
python scripts/plot_saturation_assisted_example.py
```

The first command after installation verifies and evaluates both revised IID U-Net checkpoints on the 100 fixed test realizations (Tables 4–6). The second renders Figure 8 from the archived prediction fields for realization 0017. Results are saved under `outputs/`.

| Manuscript task | Inputs | Targets |
|---|---|---|
| 1. Saturation estimation | RTM image | Hydrate and free-gas saturation |
| 2. Acoustic-property reconstruction | RTM image and smooth migration velocity; optional predicted saturations | P-wave velocity and acoustic impedance |

[Data access](docs/DATA_ACCESS.md) · [Array layout](docs/DATA_LAYOUT.md) · [Training, baselines and validation](docs/REPRODUCIBILITY.md) · [Migration and geological interfaces](docs/IMAGING_VALIDATION.md)
