# Benchmark reproduction

Use the [full Science Data Bank release](https://doi.org/10.57760/sciencedb.013j7) for training. In the commands below, replace DATA/metadata with the extracted metadata directory. On Windows each command may be run as one line. The published filenames retain the original task indices: train_ngh_seis_task2.py trains manuscript Task 1 (saturation); train_ngh_seis_task1.py trains manuscript Task 2 (acoustic properties).

## Tables 4–6

```bash
python scripts/reproduce_manuscript.py --device cpu
```

Downloads the compact test fields and two revised IID U-Net checkpoints, checks file hashes and the fixed split, and compares physical metrics with the published precision. Detailed results and differences in rounded values are in `outputs/manuscript/`. For saturation the reference MAEs are 0.00249 (hydrate) and 0.000416 (free gas), and Dice values are 0.868 and 0.765. For acoustic reconstruction the reference MAEs are 49.99 m/s and 0.132 MRayl. The original checkpoint evaluation is preserved [at its release](https://github.com/leijun9901/NGH-Seis/releases/tag/v1.0.0).

Train from initialization with the full release:

```bash
python scripts/train_ngh_seis_task2.py --release DATA/metadata --model unet --learning-rate 0.001 --epochs 100 --batch-size 8 --seed 20260824 --amp --output outputs/saturation
python scripts/train_ngh_seis_task1.py --release DATA/metadata --model unet --learning-rate 0.001 --epochs 100 --batch-size 8 --seed 20260824 --amp --output outputs/acoustic
```

Select `resunet` or `deeplabv3plus` for the other architectures. For a held-out family add `--protocol structural-ood --ood-fold FOLD_NAME` and specify a separate output directory. The corresponding fold determines the training calibration. Models use validation-selected checkpoints and a fixed 100-epoch budget. Independent retraining may produce numerical differences. See the [recorded DeepLabV3+ reruns](../metadata/fresh_training_reproduction.json).

## Position-wise mean and Table 7

```bash
python scripts/position_template_baseline.py --release DATA/metadata --methods mean --output outputs/position_mean.json
python scripts/run_task1_input_ablation.py --release DATA/metadata --mode rtm_plus_smooth_v --learning-rate 0.0008 --epochs 100 --batch-size 8 --seed 20260824 --amp --output outputs/ablation_both
```

Use separate outputs for `smooth_v_only` and `rtm_only`. Table 7 uses absolute velocity and log-impedance targets, zeroing each omitted input. Its three ablations retain their original learning rate of 0.0008.

## Figure 8 and saturation-assisted reconstruction

```bash
python scripts/plot_saturation_assisted_example.py
```

This redraws the published comparison from the archived [sample fields](../examples/figure8/sample_0017.npz). For model training and inference from the full release, first train the two-input DeepLabV3+ acoustic baseline with the Table 6 command above (`--model deeplabv3plus --output outputs/baseline`). Then run:

```bash
python scripts/generate_saturation_priors.py --release DATA/metadata --output outputs/priors
python scripts/train_ngh_seis_task1.py --release DATA/metadata --model deeplabv3plus --saturation-priors outputs/priors --learning-rate 0.001 --epochs 100 --batch-size 8 --seed 20260824 --amp --output outputs/assisted
python scripts/compare_saturation_assistance.py --release DATA/metadata --priors outputs/priors --baseline outputs/baseline/best.pt --assisted outputs/assisted/best.pt --output outputs/paired
python scripts/plot_saturation_assisted_example.py --fields outputs/paired/sample_0017.npz --output outputs/paired/figure8.png
```

The five saturation models use the [fixed IID folds and 72-epoch schedule](../metadata/saturation_prior_protocol.json), CUDA AMP, and a shared amplitude calibration calculated from the IID training partition. The schedule was selected in the original saturation validation run. Each training realization receives only its held-out prediction. Validation and test use the average of five sigmoid outputs. The acoustic loader appends normalized predicted Sh and Sg after applying the same spatial support, before joint horizontal augmentation. The paired evaluation recomputes zero-saturation backgrounds, regional anomaly categories and pixel-weighted MAEs across the fixed test split. See the [reference regional results](../metadata/saturation_assistance_results.json). Comparison concerns a single seed in this synthetic benchmark.

The assisted comparison adds five 72-epoch Task 1 fits (360 fold-epochs on overlapping training subsets). For each validation or test realization, the five saturation predictions are averaged before one acoustic-model prediction. The downloadable revised checkpoints cover the two IID U-Net baselines. The individual [regional anomaly results](../metadata/saturation_assistance_regional_means.csv) and the Figure 8 fields can be inspected directly. To reproduce the assisted model predictions from the inputs, use the training commands above.

The archived benchmark source is [revision 9b841ed](https://github.com/leijun9901/NGH-Seis/tree/9b841ed7fb6056e107b39c54c3ac417cb8032e49). The corresponding downloadable evaluation assets are attached to the [manuscript-benchmarks release](https://github.com/leijun9901/NGH-Seis/releases/tag/manuscript-benchmarks). The [S2/S3 reconstruction instructions](IMAGING_VALIDATION.md#rebuild-figures-s2-and-s3) accompany the field-comparison scripts.

## Property mapping and imaging validation

```bash
python scripts/check_property_sensitivity.py
```

The calculation evaluates 144 saturation curves and 32 prescribed property states. Its single-parameter comparisons give maximum absolute Vp changes of 192.98 m/s for critical porosity and 226.66 m/s for the frame exponent relative to the nominal settings. This measures sensitivity within the generator.

[Geological interface controls](IMAGING_VALIDATION.md) · [Noise addition](NOISE_SENSITIVITY.md) · [Data access and checksums](DATA_ACCESS.md) · [Quick start](QUICKSTART.md)
