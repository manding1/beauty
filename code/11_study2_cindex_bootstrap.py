"""Step 11: buyer-level bootstrap of the gains in within-stratum Harrell's C in the Study 2 sample (step 10).

- B resamples of buyers with replacement; in each, the base / base + entry stages / base + purchase habits models are refitted
- percentile 95% CIs of the in-sample gains (computed in each resample) and the distribution of out-of-sample gains in buyers not drawn
- resamples in which a model cannot be fitted (sparse dummies) are replaced by new draws until B succeed; failures are logged
Outputs: outputs/followup/tables_v2/v2_cindex_boot.csv, v2_cindex_boot_summary.csv, logs/fu_61_cindex_boot_v2.log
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
TAB = FU / "tables_v2"
LOGF = open(FU / "logs" / "fu_61_cindex_boot_v2.log", "w", encoding="utf-8")
N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 500
STAGES = ["non-surge", "pre-surge", "early surge", "post-peak"]
STV = ["st_pre", "st_early", "st_post"]
TYPES = ["cleanser", "serum", "mask", "exfoliant", "sunscreen", "toner", "other"]


def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    LOGF.write(m + "\n"); LOGF.flush()


D = pd.read_csv(CFG.ANALYSIS / "fu_analysis_v2.csv")
for k, s in zip(STV, STAGES[1:]):
    D[k] = (D.stage == s).astype(int)
for k in TYPES:
    D[f"t_{k}"] = (D.ptype == k).astype(int)
for y in (2020, 2021, 2022):
    D[f"y{y}"] = (D.year == y).astype(int)
assert len(D) == 3228
BUYER0 = ["age", "income", "female", "edu", "shared"]
HABIT = ["log_prior", "freq"]
HIST = ["log_prior_same", "log_prior_other"]
PROD = ["claim_free", "claim_derm", "log_n_rev0", "unlinked", "price_ptile"] + [f"t_{k}" for k in TYPES]
YEAR = ["y2020", "y2021", "y2022"]
BASE = HIST + BUYER0 + PROD + YEAR
MODELS = (("base", BASE), ("base+stage", STV + BASE), ("base+habit", HABIT + BASE))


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


def fit_c(dfit, devals):
    out = {}
    for lab, xs in MODELS:
        xs = [x for x in xs if dfit[x].std() > 0]
        r = PHReg(dfit.time_c.values, dfit[xs].astype(float).values, status=dfit.event.values,
                  strata=dfit.ingredient.values, ties="breslow").fit()
        out[lab] = [harrell_c(de, de[xs].astype(float).values @ r.params) for de in devals]
    return out


pt = fit_c(D, [D])
pt = {k: v[0] for k, v in pt.items()}
log("sample C:", {k: round(v, 4) for k, v in pt.items()})
rng = np.random.default_rng(CFG.SEED)
buyers = D.buyer_id.unique()
idx_by = D.groupby("buyer_id").indices
rows, fails = [], 0
while len(rows) < N_BOOT:
    pick = rng.choice(buyers, len(buyers), replace=True)
    Db = D.iloc[np.concatenate([idx_by[x] for x in pick])].reset_index(drop=True)
    Do = D[~D.buyer_id.isin(set(pick))].reset_index(drop=True)
    try:
        c = fit_c(Db, [Db, Do])
    except Exception:            # singular Hessian and similar
        fails += 1
        continue
    ins = {k: v[0] for k, v in c.items()}; oob = {k: v[1] for k, v in c.items()}
    rows.append({"d_stage": ins["base+stage"] - ins["base"], "d_habit": ins["base+habit"] - ins["base"],
                 "oob_d_stage": oob["base+stage"] - oob["base"], "oob_d_habit": oob["base+habit"] - oob["base"]})
    if len(rows) % 100 == 0:
        log(f"  {len(rows)}/{N_BOOT} (failures {fails})")
BT = pd.DataFrame(rows)
BT["d_diff"] = BT.d_habit - BT.d_stage
BT["oob_d_diff"] = BT.oob_d_habit - BT.oob_d_stage
BT.round(6).to_csv(CFG.safe_output_path(TAB / "v2_cindex_boot.csv"), index=False)
est = {"d_stage": pt["base+stage"] - pt["base"], "d_habit": pt["base+habit"] - pt["base"]}
est["d_diff"] = est["d_habit"] - est["d_stage"]
summ = []
for k in ("d_stage", "d_habit", "d_diff"):
    lo, hi = BT[k].quantile([0.025, 0.975])
    ol, oh = BT[f"oob_{k}"].quantile([0.025, 0.975])
    summ.append({"quantity": k, "estimate": est[k], "boot_lo": lo, "boot_hi": hi,
                 "oob_mean": BT[f"oob_{k}"].mean(), "oob_lo": ol, "oob_hi": oh, "oob_share_gt0": (BT[f"oob_{k}"] > 0).mean()})
SM = pd.DataFrame(summ)
SM.round(5).to_csv(CFG.safe_output_path(TAB / "v2_cindex_boot_summary.csv"), index=False)
log(f"B = {N_BOOT}, resamples replaced after failures {fails}")
log(SM.round(4).to_string(index=False))
LOGF.close()
