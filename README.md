# SocialPulse Studio · v2.0
### The Data-Driven Social Engagement Initiative | UNLOX
Prepared for Raeshma B.

A dark, interactive Streamlit analytics application with eight workspaces, Plotly visualizations, trained machine-learning models, a SQL database and a reproducible synthetic-data pipeline.

**Evidence statement:** This is a synthetic-data demonstration, not a completed real-world study. No authorized live API extraction, real audience data, current external trends, published content or real A/B tests were supplied. Eight creative scripts are unpublished drafts. No claim of independent authorship is made.

## Quick start (Mac or Windows)
Use Python 3.11–3.13. Extract the ZIP, open Terminal in the extracted `SocialPulse_Studio` folder, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `py -m venv .venv`, `.venv\Scripts\activate` and `python` in place of `python3`. The browser opens at `http://localhost:8501`. If the browser does not open automatically, use the Local URL shown in Terminal. Keep the terminal open while using the dashboard. Internet access is needed for the initial dependency installation. The Mac launcher `Launch_SocialPulse.command` is optional; run `bash Launch_SocialPulse.command` from the extracted directory.

## Workspaces
| Workspace | Interactive functionality |
|---|---|
| Overview | Topic/date/format/time filters, KPI cards, daily/weekly/monthly growth, topic leaderboard, engagement mix, CSV export |
| Content Explorer | Select ranking metric, box plots, heatmap, growth scatter, searchable post table |
| Virality Lab | Live post configuration, predicted weighted score, historical benchmark, 12 what-if scenarios |
| Audience NLP | Live threshold-based classification, batch CSV upload, reference-label analytics, search and confusion matrix |
| A/B Experiment | Upload independent observations, configurable alpha, Welch t-test, confidence interval, distributions, export |
| Trend Radar | Select topic, history length, forecast horizon and forecasting method, compare rising topics |
| Strategy Studio | Objective-driven recommendations, minimum sample count, ranked configurations, editable creative calendar |
| Data & Validation | Dataset checks, read-only SQL query explorer, model evaluation and deliverable downloads |

Global filters affect content workspaces, not the separate experiment, original trained models or simulated trend series. All charts and default routes were checked with a lightweight UI stub and real data/model dependencies; the actual Streamlit server and browser rendering could not be tested because Streamlit was unavailable and network installation was blocked in the build environment. The supplied `tests/smoke.py` reproduces these non-browser checks.

## Reproducibility
The data, trained models and database are bundled. The first launch does not require regenerating them. To rebuild from the fixed simulation seed, use the installed environment:

```bash
python src/pipeline.py
python src/build_documents.py
python tests/smoke.py
python -m streamlit run app.py
```

The model files were created with scikit-learn 1.8.0; the requirements pin that version to reduce compatibility problems. Only load trusted model files. If models are rebuilt with another version, regenerate all outputs with that same version.

## Deploy online (optional)
Upload the extracted files (including `.streamlit/config.toml`) to a GitHub repository, then use Streamlit Community Cloud with the root `app.py` entry point. Choose Python 3.11–3.13 if offered. Do not upload credentials, private comments or local `.venv` files. No deployment has been performed.

## Methodology and data provenance
- **Content metrics:** 640 simulated posts, eight topics, 2025 historical dates. Engagement rate = 100 × (likes + shares + saves + comments) / views; weighted viral index = 100 × (likes + 2 × comments + 3 × saves + 4 × shares) / views. The viral score is an index, not probability. Save/share = saves / shares. Follower gains are attributed simulated counts, not causal effects.
- **Virality:** random forest using prepublication topic, duration, hook, caption style and posting slot. 512 training posts and chronological holdout of 128 posts. MAE 3.87, baseline MAE 4.96, R² 0.394.
- **NLP:** TF-IDF + logistic regression on sampled synthetic comments. 5,120 comments; 1,301 held-out comments from unseen template families. Accuracy 67.2%. Relatability here means explicit self-identification, not clinical sentiment or an emotional diagnosis. Reference labels and model predictions are distinct.
- **A/B:** 240 simulated independent observations, 120 per variant. Welch t-test. The app also accepts independent user-uploaded Short/Long observations; provenance and experimental assumptions are the user's responsibility. Only duration was simulated as a controlled variable.
- **Forecasts:** 2,920 simulated topic-day observations. Original seasonal regression model uses 28-day holdout, MAE 2.36 interest points; bundled seven-day forecast is Jan 1–7, 2026, not a current forecast. Interactive forecast settings fit alternative models, whose accuracy is not represented by the original MAE.
- **Recommender:** ranks observed content configurations by model prediction or historical metric, with minimum sample support. Not independently validated.
- **Data collection:** `src/import_export.py` validates a normalized authorized CSV separately; it does not fetch live API data or retrain the models. SQLite was chosen over MySQL/PostgreSQL for portability. Streamlit/Plotly is the primary visualization interface rather than Power BI/Tableau.

## Files
`app.py` (entry point), `dashboard/` (UI and analytics functions), `.streamlit/` (theme), `src/` (pipeline, import, prediction and reports), `data/` (CSV), `outputs/` (models and evaluations), `database/` (SQLite and queries), `reports/strategy_report.pdf`, `content_series/` (eight creative drafts), `tests/` (smoke checks).

## Remaining requirements for real-world completion
Acquire authorized platform data at a common post age, collect de-identified real comments and independent labels, run replicated controlled experiments, obtain real trend histories, retrain and evaluate all models, publish/test content with authorization, and revise the strategy report. Do not claim simulated results are real. The official brief is UNLOX, *The Data-Driven Social Engagement Initiative*, pages 1–3.
