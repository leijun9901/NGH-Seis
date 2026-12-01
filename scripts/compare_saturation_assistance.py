"""Evaluate paired acoustic reconstructions on the fixed IID test set using the full release."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.marine_observations import _extract_view
from scripts.train_ngh_seis_task1 import _decode
from src.datasets.ngh_seis_task1 import make_ngh_seis_task1_loader
from src.models.benchmark_models import build_benchmark_model
from src.rock_physics.blake import blake_prior_acoustic_properties


def load_model(path, channels, device):
    model = build_benchmark_model(
        "deeplabv3plus",
        in_channels=channels,
        out_channels=2,
        base_channels=32,
        output_activation="identity",
    )
    # Local training checkpoints include argparse Path objects. Read only trusted checkpoints.
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)["model"]
    )
    return model.to(device).eval()


def background(path, config):
    with np.load(path, allow_pickle=False) as data:
        phi = data["phi_full"]
        zeros = np.zeros_like(data["Sh_full"])
        settings = json.loads(str(data["metadata_json"]))
        vp, rho = blake_prior_acoustic_properties(
            phi,
            zeros,
            zeros,
            phi > 0.9,
            hydrate_response_scale=settings["hydrate_response_scale"],
            gas_patchiness=settings["gas_patchiness"],
        )
        depth = data["seafloor_m"]
    return np.stack(
        (
            _extract_view(vp, depth, config)[0],
            _extract_view(vp * rho, depth, config)[0] / 1e6,
        )
    )


def category(reference, predicted, epsilon):
    if min(abs(reference), abs(predicted)) <= epsilon:
        return "near_zero"
    if reference * predicted < 0:
        return "reversed"
    ratio = abs(predicted / reference)
    if ratio < 0.8:
        return "under"
    return "over" if ratio > 1.2 else "comparable"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", type=Path, required=True, help="Full release metadata directory"
    )
    parser.add_argument("--priors", type=Path, required=True)
    parser.add_argument(
        "--baseline", type=Path, required=True, help="Two-channel DeepLabV3+ checkpoint"
    )
    parser.add_argument(
        "--assisted",
        type=Path,
        required=True,
        help="Four-channel DeepLabV3+ checkpoint",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        load_model(args.baseline, 2, device),
        load_model(args.assisted, 4, device),
    ]
    loader = make_ngh_seis_task1_loader(
        args.release, "test", batch_size=8, seed=20260824, saturation_priors=args.priors
    )
    records = {int(r["candidate_id"]): r for r in loader.dataset.records}
    split = json.loads((args.release / "iid_splits_80_10_10.json").read_text())
    if list(records) != split["test"] or len(records) != 100:
        raise ValueError("Expected the 100 fixed IID test realizations")
    data_root = args.release.parent
    config = json.loads((data_root / "configs/ngh_seis_v1_generator.json").read_text())
    rows = []
    counts = defaultdict(Counter)
    absolute_errors = defaultdict(float)
    cells = Counter()
    for batch in loader:
        image = batch["input"].to(device)
        predictions = []
        for channels, model in zip([2, 4], models):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                residual = model(image[:, :channels].contiguous())
            physical = _decode(
                residual,
                batch["vp_baseline"].to(device),
                batch["ai_baseline"].to(device),
                loader.dataset.calibration,
            )
            predictions.append(physical.float().cpu().numpy())
        for i, cid in enumerate(batch["candidate_id"].tolist()):
            row = records[cid]
            with np.load(data_root / row["pair"], allow_pickle=False) as pair:
                sh, sg = pair["target_Sh"], pair["target_Sg"]
            truth = batch["target_physical"][i].numpy().copy()
            base, assisted = [pred[i].copy() for pred in predictions]
            for array in [truth, base, assisted]:
                array[1] /= 1e6
            bg = background(data_root / row["geology"], config)
            mask = batch["mask"][i, 0].numpy().astype(bool)
            hydrate, gas = sh >= 0.01, sg >= 0.003
            for region, selected in {
                "all": mask,
                "reservoir": mask & (hydrate | gas),
                "hydrate_only": mask & hydrate & ~gas,
                "gas_only": mask & gas & ~hydrate,
            }.items():
                n = int(selected.sum())
                if not n:
                    continue
                cells[region] += n
                for k, (prop, epsilon) in enumerate([("Vp", 1.0), ("AI", 0.005)]):
                    ref = (truth[k][selected] - bg[k][selected]).mean(dtype=np.float64)
                    record = dict(
                        candidate_id=cid,
                        region=region,
                        property=prop,
                        cells=n,
                        reference_mean=ref,
                    )
                    for label, prediction in [
                        ("baseline", base),
                        ("assisted", assisted),
                    ]:
                        anomaly = (prediction[k][selected] - bg[k][selected]).mean(
                            dtype=np.float64
                        )
                        state = category(ref, anomaly, epsilon)
                        record[label + "_mean"] = anomaly
                        record[label + "_category"] = state
                        counts[f"{region}_{prop}_{label}"][state] += 1
                        absolute_errors[(region, prop, label)] += np.abs(
                            prediction[k][selected] - truth[k][selected]
                        ).sum(dtype=np.float64)
                    rows.append(record)
            if cid == 17:
                # The published assisted panel was evaluated individually; the metrics use batches of eight.
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    residual = models[1](image[i:i + 1].contiguous())
                    single = _decode(residual, batch["vp_baseline"][i:i + 1].to(device),
                                     batch["ai_baseline"][i:i + 1].to(device), loader.dataset.calibration)
                panel = single[0].float().cpu().numpy()
                np.savez_compressed(
                    args.output / "sample_0017.npz",
                    candidate_id=cid,
                    loss_mask=mask,
                    Sh_true=sh,
                    Sg_true=sg,
                    Vp_true=truth[0],
                    AI_true_MRayl=truth[1],
                    Vp_pred=base[0],
                    AI_pred_MRayl=base[1],
                    vp=panel[0],
                    ai_mrayl=panel[1] / 1e6,
                )
    with (args.output / "regional_means.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "device": str(device),
        "counts": counts,
        "pixel_MAE": {
            "_".join(key): value / cells[key[0]]
            for key, value in absolute_errors.items()
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
