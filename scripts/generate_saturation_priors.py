"""Build normalized DeepLabV3+ out-of-fold saturation inputs for manuscript Task 2."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_ngh_seis_task2 import run_epoch
from src.datasets.ngh_seis_task2 import NGHSeisTask2Dataset
from src.models.benchmark_models import build_benchmark_model


def loader(dataset, seed, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=8,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
    )


def predict(model, dataset, seed):
    model.eval()
    with torch.no_grad():
        for batch in loader(dataset, seed):
            with torch.amp.autocast("cuda"):
                values = model(batch["input"].cuda())
            yield batch["candidate_id"].tolist(), values.float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", type=Path, required=True, help="Full release metadata directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fold-weights",
        type=Path,
        help="Reuse five fold checkpoints from this protocol",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The archived five-fold training protocol uses CUDA AMP")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    protocol = json.loads(
        (ROOT / "metadata/saturation_prior_protocol.json").read_text()
    )
    seed, folds = protocol["seed"], protocol["training_folds"]
    splits = json.loads((args.release / "iid_splits_80_10_10.json").read_text())
    if (
        sorted(sum(folds, [])) != sorted(splits["train"])
        or len(set(sum(folds, []))) != 800
    ):
        raise ValueError("Training IDs do not match the archived five-fold partition")
    datasets = {
        key: NGHSeisTask2Dataset(args.release, key, augment=False)
        for key in splits
        if key in ("train", "validation", "test")
    }
    train = datasets["train"]
    fit = NGHSeisTask2Dataset(args.release, "train", augment=True)
    means = {}
    for fold, held_ids in enumerate(folds):
        fold_seed = seed + fold
        random.seed(fold_seed)
        np.random.seed(fold_seed)
        torch.manual_seed(fold_seed)
        torch.cuda.manual_seed_all(fold_seed)
        held = set(held_ids)
        train_ids = [row["candidate_id"] for row in train.records]
        fit_indices = [i for i, cid in enumerate(train_ids) if cid not in held]
        held_indices = [i for i, cid in enumerate(train_ids) if cid in held]
        if len(held_indices) != 160 or len(fit_indices) != 640:
            raise ValueError("Unexpected IID fold size")
        model = build_benchmark_model(
            "deeplabv3plus",
            in_channels=1,
            out_channels=2,
            base_channels=32,
            output_activation="sigmoid",
        ).cuda()
        filename = f"fold{fold + 1}.pt"
        if args.fold_weights:
            state = torch.load(
                args.fold_weights / filename, map_location="cpu", weights_only=True
            )
            if (
                set(state["holdout_ids"]) != held
                or state["seed"] != fold_seed
                or state["epochs"] != 72
            ):
                raise ValueError(f"Protocol mismatch in {filename}")
            model.load_state_dict(state["model"])
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.001, weight_decay=1e-4
            )
            for epoch, rate in enumerate(protocol["learning_rates"]):
                for group in optimizer.param_groups:
                    group["lr"] = rate
                batches = loader(
                    Subset(fit, fit_indices), fold_seed + epoch, shuffle=True
                )
                run_epoch(
                    model,
                    batches,
                    torch.device("cuda"),
                    "smoothl1",
                    optimizer,
                    amp=True,
                )
                print(f"fold={fold + 1} epoch={epoch + 1}", flush=True)
            torch.save(
                dict(
                    model=model.state_dict(),
                    holdout_ids=sorted(held),
                    epochs=72,
                    seed=fold_seed,
                ),
                args.output / filename,
            )
        for ids, values in predict(model, Subset(train, held_indices), seed):
            for cid, value in zip(ids, values):
                np.save(args.output / f"{cid:04d}.npy", value)
        for key in ("validation", "test"):
            for ids, values in predict(model, datasets[key], seed):
                for cid, value in zip(ids, values):
                    if cid not in means:
                        means[cid] = np.zeros_like(value)
                    means[cid] += value / len(folds)
    for cid, value in means.items():
        np.save(args.output / f"{cid:04d}.npy", value)


if __name__ == "__main__":
    main()
