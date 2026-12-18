# Bootstrap runs (steps 11 and 13)

Buyer-level bootstraps of the gains in Harrell's C (500 resamples each) for a study of
trend timing, purchase habits, and repurchase of skincare ingredients.

## Data

The two input files are included:

- `data/analysis/fu_analysis_v2.csv`: one row per trial purchase (step 10)
- `outputs/followup/tables_v3_habit/h3_trial_measures.csv`: habit measures per trial purchase (step 12)

Both are derived from Open e-commerce 1.0 (Berke et al.; Harvard Dataverse,
https://doi.org/10.7910/DVN/YGLYDY), released under CC0 1.0. `buyer_id` is the survey response ID
of that dataset, and the demographic columns are its survey items. Users of these files must not
attempt to identify participants. Product variables were matched from Amazon Reviews 2023
(McAuley Lab, https://amazon-reviews-2023.github.io/).

## Running

```
pip install pandas==3.0.3 numpy==2.4.6 scipy==1.17.1 statsmodels==0.14.6
cd code
python 11_study2_cindex_bootstrap.py
python 13_study2_habit_cindex_bootstrap.py
```

The seed is fixed (`config.SEED`), so the same package versions give the same numbers.

Results: `outputs/followup/tables_v2/v2_cindex_boot*.csv`,
`outputs/followup/tables_v3_habit/h3_cindex_boot*.csv`, logs in `outputs/followup/logs/`.
