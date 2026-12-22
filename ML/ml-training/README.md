# AquaSentinel Dataset Engineering Pipeline (`ml-training/`)

## 1. Directory Structure

```text
ml-training/
├── dataset/
│   ├── raw/                        # Original unmodified images grouped by category
│   ├── processed/                  # Preprocessed 224x224 RGB letterboxed images + manifest
│   ├── rejected/                   # Quarantined corrupted/unsupported/duplicate files
│   └── splits/                     # Stratified, incident-grouped train/validation/test splits
├── annotations/
│   ├── labels.csv                  # Master annotation table
│   ├── dataset_sources.csv         # Source & license registry
│   └── annotation_guidelines.md    # Edge-case labeling rules
├── scripts/
│   ├── validate_images.py          # Format, corruption, dimension, and quality validation
│   ├── remove_duplicates.py        # SHA-256 + perceptual dHash duplicate detection
│   ├── generate_annotations.py     # Safe CSV discovery, sync, and taxonomy validation
│   ├── split_dataset.py            # 70/15/15 stratified incident-grouped splitting
│   ├── preprocess_images.py        # EXIF + RGB + 224x224 letterbox preprocessing
│   ├── dataset_statistics.py       # Distribution, imbalance, and leakage metrics
│   └── generate_dataset_report.py  # Self-contained HTML + JSON report generator
├── configs/
│   └── dataset_config.yaml         # Central YAML configuration
├── ui/
│   └── app.py                      # Local dataset management web interface (port 8001)
├── tests/
│   └── test_dataset_pipeline.py    # Automated pipeline tests (synthetic fixtures)
└── reports/                        # Generated JSON & HTML reports
```

## 2. Exact Windows PowerShell Execution Commands

```powershell
cd ml-training
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/validate_images.py
python scripts/remove_duplicates.py
python scripts/generate_annotations.py
python scripts/split_dataset.py
python scripts/preprocess_images.py
python scripts/dataset_statistics.py
python scripts/generate_dataset_report.py
```

## 3. Running Tests

```powershell
cd ml-training
python -m unittest discover -s tests -v
```

## 4. Launching the Local Dataset Management UI

```powershell
cd ml-training
python -m uvicorn ui.app:app --host 127.0.0.1 --port 8001
```

Open `http://127.0.0.1:8001` in your browser to upload images, edit annotations, review flagged images, inspect duplicates/statistics, and export `labels.csv`.
