# AGENTS.md

## Cursor Cloud specific instructions

### Overview

This is a single-script Python CLI tool (`make_synthetic.py`) that generates synthetic fraud-detection datasets for Amazon Fraud Detector. It uses scikit-learn, CatBoost, Faker, and pandas to create labeled transaction data, optionally uploading to S3.

### Python version

This project requires **Python 3.8** (installed via `deadsnakes` PPA as `python3.8`). The code uses `sklearn.preprocessing.Imputer` (removed in sklearn 0.22) and `fake.seed()` on Faker instances (removed in Faker >= 3.0), so modern Python/library versions are incompatible.

### Virtual environment

A venv is located at `/workspace/.venv` (Python 3.8). Always activate it before running:

```
source /workspace/.venv/bin/activate
```

### Running the application

```
source /workspace/.venv/bin/activate
mkdir -p ./data
python make_synthetic.py config_newaccount_synth.json
```

Output goes to `./data/` — a CSV dataset and a `.txt` model performance report.

### Key dependency version constraints

Pinned versions in `requirements.txt` are critical. Do not upgrade these without testing:

- `scikit-learn==0.21.3` — last version with `sklearn.preprocessing.Imputer`
- `Faker==2.0.5` — last version supporting `fake.seed()` on instances
- `catboost==1.0.6` — binary-compatible with `numpy==1.21.6`
- `numpy==1.21.6` — must stay < 1.24 (sklearn 0.21.3 uses deprecated `np.int`)

Building sklearn 0.21.3 from source requires `Cython<3`, `wheel`, and `setuptools<68` to be installed first.

### S3 upload

S3 upload is disabled by default (`"s3_upload": "False"` in config). No AWS credentials are needed for local development.

### Lint / test

There is no linter configuration or test suite in this repo. The code can be checked with:

```
python -m py_compile make_synthetic.py
```

### No services required

This is a standalone CLI tool with no web server, database, or background services.
