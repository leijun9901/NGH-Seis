"""Render manuscript Figure 8 from the archived candidate 0017 fields."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fields", type=Path, default=ROOT / "examples/figure8/sample_0017.npz"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/figure8.png")
    args = parser.parse_args()
    with np.load(args.fields, allow_pickle=False) as archive:
        if int(archive["candidate_id"]) != 17:
            raise ValueError("Figure 8 corresponds to candidate 0017")
        data = dict(archive)
    depth = np.arange(512) * 0.003 - 0.192
    distance = np.arange(95) * 0.0375
    visible = (depth >= 0.15 - 1e-8) & (depth <= 0.675 + 1e-8)
    mask = data["loss_mask"][visible, :95].astype(bool)
    plt.rcParams.update({"font.size": 12, "pdf.fonttype": 42})
    fig, axes = plt.subplots(
        2, 3, figsize=(12.2, 5.6), sharex=True, sharey=True, layout="constrained"
    )
    for row, (key, pred, aux, palette, step, unit) in enumerate(
        [
            ("Vp_true", "Vp_pred", "vp", "viridis", 25, "Vp (m/s)"),
            (
                "AI_true_MRayl",
                "AI_pred_MRayl",
                "ai_mrayl",
                "plasma",
                0.05,
                "AI (MRayl)",
            ),
        ]
    ):
        low, high = np.percentile(data[key][visible, :95][mask], [1, 99])
        low, high = np.floor(low / step) * step, np.ceil(high / step) * step
        for col, field in enumerate([data[key], data[pred], data[aux]]):
            ax = axes[row, col]
            image = ax.pcolormesh(
                distance,
                depth[visible],
                np.ma.masked_where(~mask, field[visible, :95]),
                shading="nearest",
                cmap=palette,
                vmin=low,
                vmax=high,
                rasterized=True,
            )
            for label, level, color, style in [
                ("Sh_true", 0.01, "#b9e8fc", "solid"),
                ("Sg_true", 0.003, "#faf2df", "dashed"),
            ]:
                ax.contour(
                    distance,
                    depth[visible],
                    data[label][visible, :95],
                    levels=[level],
                    colors=[color],
                    linestyles=style,
                    linewidths=0.8,
                )
            ax.set_ylim(0.675, 0.15)
            ax.set_xlim(0, distance[-1])
            ax.set_yticks([0.2, 0.4, 0.6])
            ax.set_xticks([0, 1, 2, 3])
            ax.text(
                0.018,
                0.965,
                "abcdef"[3 * row + col],
                transform=ax.transAxes,
                va="top",
                weight="bold",
                bbox=dict(facecolor="white", alpha=0.9, edgecolor="none", pad=1.8),
            )
            if not row:
                ax.set_title(
                    ["Reference", "Two-input baseline", "With predicted saturations"][
                        col
                    ]
                )
            if not col:
                ax.set_ylabel("Depth below seafloor (km)")
            if row:
                ax.set_xlabel("Distance (km)")
        bar = fig.colorbar(
            image, ax=axes[row, :].tolist(), extend="both", pad=0.015, shrink=0.92
        )
        bar.set_label(unit)
        print(unit, low, high)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
