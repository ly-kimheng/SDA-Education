# Education Resource Equity Dashboard

Streamlit dashboard for the project *Educational Resource Equity Across Cambodian Provinces (2015–2022)*.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Run these inside the `dashboard/` folder. Data is read from `dashboard/data/cleaned_education_2015_2022.csv`, or from `../data/processed/` if it is not there.

## Pages
1. **Overall**: national totals, shares by province, growth since the first year
2. **Resource Distribution** (RQ1): CV, parity index, heatmap, per-student indicators
3. **Student-Teacher Ratio** (RQ2): trend with 95% CI, rankings, repeated-measures ANOVA
4. **Resources vs Enrollment** (RQ3): scatter, Pearson/Spearman, simple regression, pressure ranking

Sidebar filters (years, provinces) apply to every page.
