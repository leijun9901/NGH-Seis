"""Rebuild supplementary Figures S2 and S3 from the public source files."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import requests
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import hilbert


SOURCES = Path(__file__).resolve().parents[1] / "metadata/field_comparison_sources.json"


def verify(path, record):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def borehole_data(records, directory, session):
    directory.mkdir(parents=True, exist_ok=True)
    observations = []
    for record in records:
        path = directory / record["file"]
        if not path.exists():
            response = session.get(record["url"], timeout=60)
            response.raise_for_status()
            content = response.content
            if hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise ValueError(f"Unexpected download for {path.name}")
            path.write_bytes(content)
        verify(path, record)
        if not record["included"]:
            continue
        lines = path.read_text(encoding="ascii").splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith("DEPTH"))
        values = np.loadtxt(lines[header + 2 :])
        if record["measurement"] == "processed_sonic_VP2":
            values = values[:, [0, 6]]
            values = values[np.isfinite(values).all(axis=1) & (values[:, 1] > 0)]
            values[:, 1] *= 1000
        for depth, vp in values:
            observations.append((record["hole"], record["measurement"], depth, vp))
    return observations


def velocity_profiles(root, manifest):
    if len(manifest) != 1000 or len({r["pair"] for r in manifest}) != 1000:
        raise ValueError("Figure S2 requires the 1,000 distinct released pairs.")
    shape = (len(manifest), 448, 95)
    reference = np.empty(shape, np.float32)
    migration = np.empty_like(reference)
    category = np.empty(shape, np.uint8)
    for i, row in enumerate(manifest):
        path = root / row["pair"]
        verify(path, row["files"]["pair"])
        with np.load(path, allow_pickle=False) as data:
            reference[i] = data["auxiliary_Vp"][64:, :95]
            migration[i] = data["migration_Vp"][64:, :95]
            sh = data["target_Sh"][64:, :95]
            sg = data["target_Sg"][64:, :95]
            category[i] = (sh >= 0.01).astype(np.uint8) + 2 * (sg >= 0.003).astype(
                np.uint8
            )
    result = {
        "depth_m": np.arange(448) * 3.0,
        "migration_mean": migration.mean(axis=(0, 2), dtype=np.float64),
    }
    for name, value in [("background", 0), ("hydrate", 1)]:
        quantiles = np.full((448, 3), np.nan)
        counts = np.zeros(448, dtype=int)
        for z in range(448):
            samples = reference[:, z][category[:, z] == value]
            counts[z] = len(samples)
            if len(samples):
                quantiles[z] = np.percentile(samples, [5, 50, 95])
        result[name] = quantiles
        result[name + "_counts"] = counts
    return result


def field_tile(path):
    # Header and trace layout of the checksum-verified depth-migrated EW0008 volume.
    traces = np.memmap(path, mode="r", dtype="u1", offset=3600).reshape(
        -1, 240 + 2668 * 4
    )
    inline = np.ascontiguousarray(traces[:, 188:192]).view(">i4").ravel()
    crossline = np.ascontiguousarray(traces[:, 192:196]).view(">i4").ravel()
    indices = np.flatnonzero(crossline == 650)
    indices = indices[np.argsort(inline[indices], kind="stable")]
    np.testing.assert_array_equal(inline[indices], np.arange(1, 96))
    # SEG-Y format 1 (big-endian IBM floating point).
    words = np.ascontiguousarray(traces[indices, 240:]).view(">u4")
    exponent = ((words >> 24) & 127).astype(int) - 64
    fraction = (words & 0xFFFFFF).astype(float) / 2**24
    section = (np.where(words >> 31, -1.0, 1.0) * fraction * 16.0**exponent).T.astype(
        np.float32
    )
    dz = 3.0
    start, stop = round(2550 / dz), round(3400 / dz)
    envelope = np.abs(hilbert(section, axis=0))
    picks = start + np.argmax(envelope[start:stop], axis=0)
    picks = np.rint(gaussian_filter1d(median_filter(picks, size=9), 3.0)).astype(int)
    crop = np.column_stack([section[z - 64 : z + 448, x] for x, z in enumerate(picks)])
    # Interpolate the percentile in float64 before scaling the float32 trace data.
    scale = max(float(np.percentile(np.abs(crop).astype(np.float64), 99.5)), 1e-9)
    return np.clip(crop / scale, -1, 1), picks * dz


orange = "#a95226"
ink = "#203138"
grid = "#e1e8e8"
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.3,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.edgecolor": "#758486",
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def titles(axes, names):
    for letter, ax, title in zip("abc", axes, names):
        ax.set_title(letter + "   " + title, loc="left", fontweight="bold", pad=9)


def key(col, label, **kw):
    return Line2D([], [], color=col, label=label, **kw)


def softgrid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, lw=0.65)


def imagescale(fig, rect, artist, ticks, label):
    ca = fig.add_axes(rect)
    cb = fig.colorbar(artist, cax=ca, orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, pad=2, length=2)
    cb.set_label(label, fontsize=8.7, labelpad=1.2)


def wells(p, rows, output):
    z = p["depth_m"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.097, right=0.98, top=0.89, bottom=0.26, wspace=0.13)
    titles(axes, ["Hole 994D", "Hole 995B", "Hole 997B"])
    use = z <= 700
    for ax, hole in zip(axes, ["994D", "995B", "997B"]):
        softgrid(ax)
        for name, col in [("background", "#bfd9e7"), ("hydrate", "#efd59a")]:
            dat = p[name][use]
            ax.fill_betweenx(z[use], dat[:, 0], dat[:, 2], color=col, alpha=0.80, lw=0)
        for label, col, lw, mark in [
            ("processed_sonic_VP2", "#34444a", 0.55, None),
            ("VSP_velocity", "#723c75", 1.15, "o"),
        ]:
            vals = [
                (vp, depth)
                for site, kind, depth, vp in rows
                if site == hole and kind == label
            ]
            if vals:
                ax.plot(*zip(*vals), color=col, lw=lw, marker=mark, ms=2.4)
        ax.plot(p["migration_mean"][use], z[use], color=orange, ls="--", lw=1.65)
        ax.set(
            xlim=(1100, 2350),
            ylim=(700, 0),
            xticks=[1200, 1600, 2000],
            yticks=[0, 150, 300, 450, 600],
        )
    axes[0].set_ylabel("Depth below seafloor (m)")
    fig.text(0.54, 0.165, "P-wave velocity (m/s)", ha="center")
    items = [
        Patch(facecolor="#bfd9e7", label="Background (5–95%)"),
        Patch(facecolor="#efd59a", label="Hydrate-bearing (5–95%)"),
        key(orange, "Migration mean", ls="--"),
        key("#34444a", "Sonic log"),
        key("#723c75", "VSP", marker="o", ms=3),
    ]
    fig.legend(
        handles=items,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.52, 0.005),
        columnspacing=1.35,
    )
    save(fig, output, "Figure_S2")


def seismic(data, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.098, right=0.984, bottom=0.35, top=0.86, wspace=0.12)
    titles(axes, ["EW0008 · crossline 650", "NGH-Seis · sample 0017"])
    for ax, k in zip(axes, ["field", "synthetic"]):
        im = ax.imshow(
            data[k],
            extent=(-0.01875, 3.54375, 1.3425, -0.1935),
            cmap="gray_r",
            vmin=-1,
            vmax=1,
            interpolation="nearest",
            aspect="auto",
        )
        ax.axhline(0, color="#545454", lw=0.55, ls=(0, (5, 4)))
        ax.set(
            xlabel="Distance (km)",
            xticks=[0, 1, 2, 3],
            yticks=[0, 0.4, 0.8, 1.2],
            ylim=(1.341, -0.192),
        )
    axes[0].set_ylabel("Seafloor-relative depth (km)")
    imagescale(
        fig,
        [0.33, 0.14, 0.39, 0.023],
        im,
        [-1, 0, 1],
        "Normalized amplitude (separate scales)",
    )
    save(fig, output, "Figure_S3")


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=450)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("S2", "S3", "both"), default="both")
    parser.add_argument(
        "--release",
        required=True,
        type=Path,
        help="Extracted release root containing data and metadata",
    )
    parser.add_argument(
        "--logs",
        type=Path,
        default=Path("outputs/odp"),
        help="ODP cache; missing files are downloaded",
    )
    parser.add_argument("--segy", type=Path, help="Original EW0008 SEG-Y volume (S3)")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/field_comparisons")
    )
    args = parser.parse_args()
    if args.figure in ("both", "S3") and args.segy is None:
        parser.error("--segy is required for S3")
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    manifest_path = args.release / "metadata/scientific_data_manifest.jsonl"
    manifest = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.figure in ("both", "S2"):
        with requests.Session() as session:
            session.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))
            observations = borehole_data(sources["odp"], args.logs, session)
        profiles = velocity_profiles(args.release, manifest)
        np.savez_compressed(args.output / "velocity_envelopes.npz", **profiles)
        with (args.output / "odp_velocity_observations.csv").open(
            "w", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["hole", "measurement", "depth_m", "vp_m_s"])
            writer.writerows(observations)
        wells(profiles, observations, args.output)
    if args.figure in ("both", "S3"):
        verify(args.segy, sources["ew0008"])
        field, picks = field_tile(args.segy)
        (row,) = (entry for entry in manifest if entry["candidate_id"] == 17)
        pair = args.release / row["pair"]
        verify(pair, row["files"]["pair"])
        with np.load(pair, allow_pickle=False) as data:
            synthetic = data["input_rtm_display_only"][:, :95]
        fields = dict(field=field, synthetic=synthetic, field_seafloor_picks_m=picks)
        np.savez_compressed(args.output / "field_comparison_source.npz", **fields)
        seismic(fields, args.output)


if __name__ == "__main__":
    main()
