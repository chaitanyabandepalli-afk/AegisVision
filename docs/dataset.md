# Dataset and Integrity

## Verified datasets

- Tiny-GenImage original: 1,000 images, 500 real / 500 fake.
- TIGAS selected download: 5,000 rows; 5,000 valid downloaded images.
- Group-held-out TIGAS: 2,752 train, 1,125 validation, 1,122 test.
- Combined manifest: 5,999 rows.

## Unified manifest

Run:

```powershell
.venv\Scripts\python.exe src\models\build_unified_dataset_manifest.py
```

Outputs:

- `data/manifests/aegisvision_unified_manifest.csv`
- `reports/dataset_integrity_audit.csv`
- `reports/dataset_integrity_summary.json`

The unified pipeline validates image readability, dimensions, format, mode, size, SHA-256, duplicate hashes, and split/hash/group leakage. Labels are taken from authoritative manifest fields, not inferred from filenames.

## External data

Run:

```powershell
.venv\Scripts\python.exe src\models\audit_phase3_external_datasets.py
```

Only readable nonzero files are written to `phase3_external_dataset_manifest.csv`. Zero-byte entries remain in the audit summary but are never represented as usable external images.
