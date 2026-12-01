# Data access

## Authoritative archive

NGH-Seis v1.0 is publicly available from Science Data Bank:

- Version: V1
- DOI: https://doi.org/10.57760/sciencedb.013j7
- CSTR: 31253.11.sciencedb.013j7
- Data license: CC BY 4.0
- Approximate size: 45.044 GB (41.951 GiB)

Science Data Bank is the authoritative dataset source. GitHub hosts the code, benchmark manifests, model weights and a compact evaluation subset.

## Expected extracted layout

Extract the downloaded archives into one common release root:

```text
NGH-Seis_v1.0/
├── data/
│   ├── geology/
│   ├── observations/
│   └── training_pairs/
├── quality/
│   └── rtm_reports/
├── configs/
└── metadata/
```

The full release contains 1,000 realizations and four linked files per realization, for 4,000 data files. The four files share the same four-digit `candidate_id`.

## Recommended placement

For repository-default commands, place the extracted root at:

```text
NGH-Seis/
└── outputs/
    └── NGH-Seis_v1.0/
```

Pass the extracted metadata directory to the [benchmark commands](REPRODUCIBILITY.md). The loaders read the sibling data directory.

## Verify the extracted files

```bash
python scripts/verify_scientific_data_release.py \
  /path/to/NGH-Seis_v1.0 \
  /path/to/NGH-Seis_v1.0/metadata/accepted_manifest.json --mode sha256
```

The reviewer-revision audit checked all 1,000 realizations and 4,000 files in the authors' frozen local release against SHA-256 records, with no failures. A fresh complete download from Science Data Bank was not performed in that audit. Run this command on your downloaded copy; local verification does not establish remote transfer integrity.
