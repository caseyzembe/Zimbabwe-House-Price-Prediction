# Zimbabwe House Price Prediction

This project collects public Zimbabwe house listings and photos, explores the cleaned data, and compares two USD asking-price models. The included snapshot was collected from Property.co.zw on 22 November 2026.

## Repository contents

- `data/houses.csv` — collected listing dataset. `listing_id` is the stable property identifier.
- `data_dictionary.csv` — short descriptions and examples for each dataset field.
- `images/` — downloaded listing photos. Each filename begins with its listing ID, for example `259991_<photo-id>.webp`; the relative paths are recorded in `photo_paths_json`.
- `src/scrape_listings.py` — polite, robots.txt-aware listing and photo collector.
- `src/train_models.py` — training and evaluation implementation.
- `notebooks/01_clean_explore.ipynb` — cleaning, exploratory analysis, and USD target creation.
- `notebooks/02_fit_models.ipynb` — model fitting, hold-out evaluation, and residual diagnostics.
- `reports/` — generated EDA/model outputs and the concise findings report.
- `models/` — fitted model artifacts and metadata created by the modeling notebook.

## Setup

Use Python 3.14 (the included environment and notebooks were tested with Python 3.14). From the repository root in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the analysis and models

Run the cleaning/EDA notebook first, then the modeling notebook:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\01_clean_explore.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\02_fit_models.ipynb
```

The notebooks find the project root from `data\houses.csv`, so these commands can be run from the repository root. EDA tables and figures are written to `reports/eda/`; model scores, predictions, residual diagnostics, and plots are written to `reports/modeling/`. Trained estimators and metadata are saved to `models/`.

The model notebook compares a Ridge regression with a multimodal neural model. The latter uses trainable text embeddings and local 16×16 RGB photo features; it does not download pretrained image weights. Evaluation uses a seeded, price-stratified train/validation/test split.

## Refresh the collected dataset

The current CSV and photos are already included; collection is optional. To add a small batch:

```powershell
python src\scrape_listings.py --max-listings 25
```

Use `python src\scrape_listings.py --help` to see all options. The collector defaults to a 2-second delay, requires at least a 1-second delay, checks `robots.txt`, and stops on disallowed URLs or HTTP 429 responses. Confirm the source site's terms and robots rules before collecting; do not bypass restrictions. With `--max-listings 0` (the default), collection may continue through all available sitemap listings.

## Currency assumption

The source explicitly labels 749 of 2,646 records as USD and leaves 1,897 currency fields blank. The analysis treats all positive numeric prices as USD, as an explicit project assumption—not as a verified conversion. Listings with no positive numeric price are excluded from model fitting. Validate the assumption before using estimates for financial decisions.

See [reports/house_price_report.md](reports/house_price_report.md) for findings and limitations.
