# DS Interview Kit

A self-contained toolkit for data science take-homes and live interviews. Drop in a dataset, run EDA, build a model, explain it, and wrap it for production — all from copy-paste-ready recipes.

---

## Project Layout

```
src/
  eda/config.py           dataset config registry for the Streamlit app
  eda/views.py            reusable EDA functions (missing values, distributions, correlation)
  features.py             time features, imputation, encoding helpers
  ingest.py               CSV / JSON loaders with basic validation
  model.py                cross-validated training, save/load pipeline
  predict.py              inference entrypoint

recipes/
  load_data.py            ingest any format; always run first
  eda.py                  summary stats, distributions, correlation heatmap
  streamlit_eda.py        interactive EDA Streamlit app
  feature_eng.py          lag, rolling, time, frequency encoding
  attribution.py          logistic attribution, SHAP, Markov chain
  predictive_model.py     MLJAR AutoML — leaderboard + HTML report
  lgbm_train.py           manual LightGBM training with early stopping
  production_pipeline.py  sklearn Pipeline builder, CV eval, serialisation
  evaluate.py             classification + regression metrics and plots
  llm_call.py             Claude / HuggingFace text inference + embeddings

scripts/
  test_recipes.py         end-to-end smoke test (churn dataset)

tests/
  test_eda_config.py      dataset config unit tests
  test_eda_views.py       EDA view function unit tests

docs/
  interview_playbook.md   tactical guide: decision trees, scenario playbooks, prompt cheatsheet
```

---

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd ds-interview-kit
uv sync
```

Copy `.env.example` to `.env` and fill in API keys if you intend to use `llm_call.py`.

---

## Quick Start

```bash
# 1. Drop dataset into data/raw/

# 2. Profile it immediately
uv run python -c "
from recipes.load_data import load
from recipes.eda import summary
df = load('data/raw/YOUR_FILE.csv')
summary(df)
"

# 3. Interactive EDA in the browser
PYTHONPATH=src uv run streamlit run recipes/streamlit_eda.py

# 4. AutoML model selection (hold out test set first)
uv run python -c "
from recipes.load_data import load
from recipes.predictive_model import compare, explain
from sklearn.model_selection import train_test_split

df = load('data/raw/YOUR_FILE.csv')
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42,
                                     stratify=df['TARGET_COL'])
automl, lb = compare(train_df, target='TARGET_COL', mode='Explain')
explain(automl)
# Open models/automl_TARGET_COL/README.html for SHAP plots + model cards
"
```

---

## Decision Tree

```
Dataset arrives
    │
    ├─ Step 1 (always)  → load_data.py + eda.py
    │
    ├─ Text columns?    → llm_call.py (classify / embed / summarise)
    │
    ├─ Date column?     → feature_eng: add_time_features() + add_lag_features()
    │                   → streamlit_eda.py Time Series tab
    │
    ├─ "What drove X?"  → attribution.py
    │     feature matrix + binary outcome  → logistic_attribution()
    │     trained model available          → shap_attribution()
    │     user journey sequences           → markov_attribution()
    │
    ├─ "What predicts X?" → predictive_model.py (MLJAR)
    │                       → production_pipeline.py (wrap winner)
    │
    └─ Step last (always) → evaluate.py
```

---

## Running Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

> **Note:** `uv run pytest` may resolve to a sibling project's venv. Use the local `.venv` directly as shown above.

---

## MLJAR Mode Reference

| Mode | When | Typical time |
|---|---|---|
| `"Explain"` | First pass, time pressure | ~1 min |
| `"Perform"` | Final model selection | ~5–10 min |
| `"Compete"` | Max accuracy, unlimited time | 30+ min |

---

## Attribution Method Reference

| Method | Input | Best for |
|---|---|---|
| `logistic_attribution` | Feature matrix + binary target | Quick feature ranking |
| `shap_attribution` | Trained model + features | Per-prediction explanation |
| `markov_attribution` | User journey sequences | Multi-touch marketing credit |

---

## Interview Strategy

See [`docs/interview_playbook.md`](docs/interview_playbook.md) for scenario playbooks (churn, attribution, time series, NLP, open-ended), a Claude prompt cheatsheet, and a quick-start checklist for interview day.
