# Interview Playbook

Tactical guide for using this repo on a data science take-home or live interview.
Read this before the interview, not during.

---

## Repo Map

```
recipes/
  load_data.py          always first — ingest any format
  eda.py                always second — snapshot stats, distributions, correlation
  streamlit_eda.py      interactive EDA UI (distributions, time series, correlation)
  feature_eng.py        pick functions per dataset — time, lag, rolling, encoding
  attribution.py        "what drove X?" — logistic, SHAP, Markov chain
  predictive_model.py   "what predicts X?" — MLJAR AutoML, leaderboard, report
  lgbm_train.py         full control training — when you want to tune manually
  production_pipeline.py  wrap any model for deployment + serialise
  evaluate.py           classification + regression metrics and plots
  llm_call.py           text data, embeddings, Claude / HuggingFace inference
      Streamlit EDA app modules
scripts/test_recipes.py end-to-end reference — validated on churn dataset
data/raw/churn.csv      validated test dataset (Telco Customer Churn, 7043 rows)
```

---

## Decision Tree: What to Run First

```
Dataset arrives
    │
    ├─ Step 1: ALWAYS → load_data.py + eda.py
    │
    ├─ Has text columns?
    │   └─ Yes → llm_call.py (classify / embed / summarise)
    │
    ├─ Has a date / timestamp column?
    │   └─ Yes → feature_eng: add_time_features() + add_lag_features()
    │          → streamlit_eda.py Time Series tab
    │
    ├─ Question type?
    │   ├─ "What drove / caused X?"  → attribution.py
    │   │     feature matrix + binary outcome  → logistic_attribution()
    │   │     have a trained model             → shap_attribution()
    │   │     user journey sequences           → markov_attribution()
    │   │
    │   ├─ "What predicts X?" / "Build a model" → predictive_model.py (MLJAR)
    │   │     then wrap winner                  → production_pipeline.py
    │   │
    │   └─ "Optimise / fine-tune"  → lgbm_train.py (full control)
    │
    └─ Step last: ALWAYS → evaluate.py
```

---

## Scenario Playbook

### A — Classic take-home: predict churn / fraud / LTV

**Recipe sequence**
```
load_data → eda → feature_eng → predictive_model.compare(mode="Explain")
→ evaluate → production_pipeline → logistic_attribution (for interpretation)
```

**Prompt keywords to give Claude**
- *"Here is the schema. What's the target, what type of problem is this?"*
- *"Profile this dataset — nulls, distributions, class balance."*
- *"Run feature engineering for a tabular classification problem."*
- *"Compare models and show me the leaderboard."*
- *"Wrap the winner in a production pipeline."*
- *"Interpret the top features — what's the business story?"*

---

### B — Marketing / growth: what drove conversions or revenue?

**Recipe sequence**
```
load_data → eda
→ attribution.markov_attribution()    if journey / touchpoint sequences exist
→ attribution.logistic_attribution()  if feature matrix + binary outcome
→ attribution.shap_attribution()      if a model already exists
```

**Prompt keywords**
- *"We have touchpoint data. Which channels deserve credit for conversion?"*
- *"Build a Markov chain attribution model over these user journeys."*
- *"Which features are most associated with high LTV?"*
- *"Compare last-touch vs data-driven attribution."*

---

### C — Time series / forecasting

**Recipe sequence**
```
load_data → eda
→ feature_eng.add_time_features()
→ feature_eng.add_lag_features()
→ feature_eng.add_rolling_features()
→ lgbm_train  (handles time features well, fast)
→ evaluate
```

**Streamlit shortcut:** Time Series tab in `streamlit_eda.py`

**Prompt keywords**
- *"Detect seasonality and trend in this metric."*
- *"Build lag and rolling features for a forecasting model."*
- *"What's the week-over-week pattern?"*
- *"Forecast next month with a confidence interval."*

---

### D — Open-ended / exploratory: "tell us something interesting"

**Recipe sequence**
```
load_data → eda.plot_correlation()
          → eda.target_analysis()          if a target column exists
          → feature_eng.frequency_encode() reveal segment sizes
          → logistic_attribution()         quick feature ranking without full model
```

**Prompt keywords**
- *"Summarise this dataset in 3 business insights."*
- *"Find the strongest predictors of X without building a full model."*
- *"What segments behave differently? Show the splits."*
- *"Is there a Simpson's paradox lurking in this data?"*

---

### E — NLP / text data

**Recipe sequence**
```
load_data → llm_call.call_claude()      zero-shot classify / summarise
          → llm_call.get_embeddings()   embed for similarity / clustering
          → feature_eng                 engineer structured cols alongside text
          → predictive_model            combine text + structured features
```

**Prompt keywords**
- *"Classify these support tickets into categories."*
- *"Summarise customer feedback themes."*
- *"Embed these descriptions and find similar items."*
- *"Which text features predict churn?"*

---

## Prompt Keywords Cheatsheet

| Situation | Give Claude this framing |
|---|---|
| Problem ambiguous | *"Here is the README. What is the ML task, what's the target, what are the ambiguities?"* |
| Data just arrived | *"Profile this dataset — shape, dtypes, nulls, class balance, obvious data quality issues."* |
| Feature decisions | *"Given these columns, which features are worth engineering? What would you drop?"* |
| Model selection | *"Run MLJAR in Explain mode, show me the leaderboard, tell me which model to use and why."* |
| Interpreting results | *"AUC is 0.84. Is that good for this problem? What does the confusion matrix tell us?"* |
| Stakeholder story | *"Translate these SHAP values into a 3-bullet business summary a non-technical exec would understand."* |
| Scope decision | *"We have 90 minutes left. What should we prioritise — better features, better model, or better evaluation?"* |
| Wrap-up | *"What did we leave out and what would you tackle next with more time?"* |

---

## What Will Impress

**Hold out test data before AutoML.**
Already wired into `scripts/test_recipes.py`. Signals you understand leakage.

**Lead with EDA, not modelling.**
Interviewers watch whether you look at the data first. Always run `eda.summary()` before writing any model code.

**Name the tradeoff explicitly.**
"I chose `mode='Explain'` for speed during exploration; switching to `'Perform'` would likely gain 1-2 AUC points with more compute time."

**Show the HTML report unprompted.**
MLJAR writes SHAP plots, decision boundaries, and model cards to `models/automl_<name>/README.html`. Open it in a browser during the debrief — it reads as polish.

**Distinguish attribution from prediction.**
If they ask "what *drives* X?", reach for `attribution.py`, not a predictive model. The distinction signals ML maturity and clear thinking about causal vs. associative questions.

**State what you left out.**
A clean "given 2 hours, I skipped hyperparameter tuning and feature selection — next steps would be X" is stronger than pretending the work is complete.

---

## Quick-Start on Interview Day

```bash
# 1. Drop their dataset into data/raw/

# 2. Run EDA immediately while you read the problem statement
uv run python -c "
from recipes.load_data import load
from recipes.eda import summary
df = load('data/raw/THEIR_FILE.csv')
summary(df)
"

# 3. Launch Streamlit for interactive exploration
PYTHONPATH=src uv run streamlit run recipes/streamlit_eda.py

# 4. Once you know the target, run MLJAR
uv run python -c "
from recipes.load_data import load
from recipes.predictive_model import compare, explain
from sklearn.model_selection import train_test_split

df = load('data/raw/THEIR_FILE.csv')
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42,
                                     stratify=df['TARGET_COL'])
automl, lb = compare(train_df, target='TARGET_COL', mode='Explain')
explain(automl)
# Open models/automl_TARGET_COL/README.html in browser
"
```

---

## MLJAR Mode Guide

| Mode | When to use | Typical time |
|---|---|---|
| `"Explain"` | First pass, exploration, time pressure | ~1 min |
| `"Perform"` | Final model selection, balanced quality | ~5-10 min |
| `"Compete"` | Max accuracy, time not a constraint | 30+ min |

---

## Attribution Model Guide

| Method | Input required | Best for |
|---|---|---|
| `logistic_attribution` | Feature matrix + binary target | Quick feature ranking, any tabular data |
| `shap_attribution` | Trained model + feature matrix | Per-prediction explanation, non-linear models |
| `markov_attribution` | User journey sequences (user_id, channel, converted) | Marketing channel credit, multi-touch paths |
