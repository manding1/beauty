"""Step 13 (post hoc): buyer-level bootstrap of the gains in within-stratum Harrell's C for the habit analyses of step 12.

Same method as step 11 (buyer resamples with replacement, models refitted in each resample, percentile CIs of in-sample gains).
Gains in C when adding to the base model: (a) entry stages, (b) purchase habits (main-model variables), (c) overall shopping, (d) repetition measures.
Trials for which the repetition measures cannot be computed (no prior-year beauty purchases, fewer than 3 purchase days) carry indicators that
themselves reflect volume, so the comparison is repeated in trials for which both measures can be computed (no indicators).

Inputs: data/analysis/fu_analysis_v2.csv, outputs/followup/tables_v3_habit/h3_trial_measures.csv (step 12)
Outputs: outputs/followup/tables_v3_habit/h3_cindex_boot.csv, h3_cindex_boot_summary.csv, logs/fu_111_habit_cindex_boot.log
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

import config as CFG

warnings.filterwarnings("ignore")
FU = CFG.OUTPUTS / "followup"
TAB = FU / "tables_v3_habit"
LOGF = open(FU / "logs" / "fu_111_habit_cindex_boot.log", "w", encoding="utf-8")
N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 500
STAGES = ["non-surge", "pre-surge", "early surge", "post-peak"]
STV = ["st_pre", "st_early", "st_post"]
TYPES = ["cleanser", "serum", "mask", "exfoliant", "sunscreen", "toner", "other"]


def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    LOGF.write(m + "\n"); LOGF.flush()


D = pd.read_csv(CFG.ANALYSIS / "fu_analysis_v2.csv")
D = D.merge(pd.read_csv(TAB / "h3_trial_measures.csv").drop(columns=["buyer_id"]), on="tid", how="left")
for k, s in zip(STV, STAGES[1:]):
    D[k] = (D.stage == s).astype(int)
for k in TYPES:
    D[f"t_{k}"] = (D.ptype == k).astype(int)
for y in (2020, 2021, 2022):
    D[f"y{y}"] = (D.year == y).astype(int)
assert len(D) == 3228 and D.log_total.notna().all()
BUYER0 = ["age", "income", "female", "edu", "shared"]
HABIT = ["log_prior", "freq"]
HIST = ["log_prior_same", "log_prior_other"]
PROD = ["claim_free", "claim_derm", "log_n_rev0", "unlinked", "price_ptile"] + [f"t_{k}" for k in TYPES]
YEAR = ["y2020", "y2021", "y2022"]
BASE = HIST + BUYER0 + PROD + YEAR
FULL = (("base", BASE), ("stage", STV + BASE), ("habit", HABIT + BASE), ("total", ["log_total"] + BASE),
        ("repeat", ["rep_rate", "rep_na", "cv_gap", "cv_na"] + BASE))
SUB = (("base", BASE), ("stage", STV + BASE), ("habit", HABIT + BASE), ("repeat", ["rep_rate", "cv_gap"] + BASE),
       ("habit+repeat", HABIT + ["rep_rate", "cv_gap"] + BASE))
DS = D[D.cv_na == 0].reset_index(drop=True)          # trials for which both repetition measures can be computed
assert (DS.rep_na == 0).all()
log(f"all {len(D):,} | subsample with repetition measures {len(DS):,} (buyers {DS.buyer_id.nunique():,}, repurchases {int(DS.event.sum()):,})")


def harrell_c(d, lp):
    conc = disc = ties = 0.0
    for _, g in d.assign(lp=lp).groupby("ingredient"):
        tt, ee, ll = g.time_c.values, g.event.values, g.lp.values
        i = np.where(ee == 1)[0]
        if len(i) == 0:
            continue
        comp = tt[i][:, None] < tt[None, :]
        dl = ll[i][:, None] - ll[None, :]
        conc += (comp & (dl > 0)).sum(); disc += (comp & (dl < 0)).sum(); ties += (comp & (dl == 0)).sum()
    return (conc + 0.5 * ties) / (conc + disc + ties)


def fit_c(d, models):
    out = {}
    for lab, xs in models:
        xs = [x for x in xs if d[x].std() > 0]
        r = PHReg(d.time_c.values, d[xs].astype(float).values, status=d.event.values,
                  strata=d.ingredient.values, ties="breslow").fit()
        out[lab] = harrell_c(d, d[xs].astype(float).values @ r.params)
    return out


def gains(c, pre):
    g = {f"{pre}d_{k}": c[k] - c["base"] for k in c if k != "base"}
    for k in [k for k in c if k not in ("base", "stage", "habit+repeat")]:
        g[f"{pre}diff_{k}_vs_stage"] = g[f"{pre}d_{k}"] - g[f"{pre}d_stage"]
    if "habit+repeat" in c:                      # what repetition measures add on top of volume (habit variables)
        g[f"{pre}repeat_over_habit"] = c["habit+repeat"] - c["habit"]
    if "total" in c:
        g[f"{pre}diff_habit_vs_total"] = g[f"{pre}d_habit"] - g[f"{pre}d_total"]
    return g


pt = {**gains(fit_c(D, FULL), "full_"), **gains(fit_c(DS, SUB), "sub_")}
log("sample estimates:", {k: round(v, 4) for k, v in pt.items()})
rng = np.random.default_rng(CFG.SEED)
rows, fails = [], 0
for name, d, models in (("full_", D, FULL), ("sub_", DS, SUB)):
    buyers = d.buyer_id.unique()
    idx_by = d.groupby("buyer_id").indices
    k = 0
    while k < N_BOOT:
        pick = rng.choice(buyers, len(buyers), replace=True)
        db = d.iloc[np.concatenate([idx_by[x] for x in pick])].reset_index(drop=True)
        try:
            g = gains(fit_c(db, models), name)
        except Exception:            # fit failure due to sparse dummies
            fails += 1
            continue
        if len(rows) <= k:
            rows.append({})
        rows[k].update(g)
        k += 1
        if k % 100 == 0:
            log(f"  {name} {k}/{N_BOOT} (cumulative failures {fails})")
BT = pd.DataFrame(rows)
BT.round(6).to_csv(CFG.safe_output_path(TAB / "h3_cindex_boot.csv"), index=False)
SM = pd.DataFrame([{"quantity": k, "estimate": pt[k], "boot_lo": BT[k].quantile(0.025), "boot_hi": BT[k].quantile(0.975),
                    "share_gt0": (BT[k] > 0).mean()} for k in pt])
SM.round(5).to_csv(CFG.safe_output_path(TAB / "h3_cindex_boot_summary.csv"), index=False)
log(f"B = {N_BOOT}, resamples replaced after failures {fails}")
log(SM.round(4).to_string(index=False))
LOGF.close()
