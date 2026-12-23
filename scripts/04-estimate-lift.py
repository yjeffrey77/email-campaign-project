################################################################################
##
## [ PROJ ] < Hillstrom Email Experiment and Uplift Targeting >
## [ FILE ] < 04-estimate-lift.py >
## [ AUTH ] < Jeffrey Yo >
## [ INIT ] < 12/23/26 >
##
################################################################################

#Goal: Estimates average lift for each email versus control with confidence
#intervals, and compares statistical to practical significance.

################################################################################

# %% libraries
## ---------------------------
## libraries
## ---------------------------
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

# %% directory paths
## ---------------------------
## directory paths
## ---------------------------
from hillstrom.paths import PROCESSED_DIR
from hillstrom.tables import start_workbook, write_tab

#tables from this script go to one workbook, one tab each (rebuilt every run)
tables_file = start_workbook("04-estimate-lift.xlsx")
from hillstrom.config import load_config

config = load_config()
alpha = config["alpha"]
seed = config["seed"]
cost = config["cost_per_email"]
margin = config["margin_per_dollar_spent"]
break_even = cost / margin

# %% helper functions
## ---------------------------
## helper functions
## ---------------------------

outcomes = ["visit", "conversion", "spend"]

#comparisons: (treatment group, comparison group, role)
#primary = each email vs no email; secondary = head to head and any email
comparisons = [
    ("mens", "control", "primary"),
    ("womens", "control", "primary"),
    ("mens", "womens", "secondary"),
    ("any email", "control", "secondary"),
]


def get_group(df, name):
    """Rows for one arm, or both email arms for 'any email'."""
    if name == "any email":
        return df[df["arm"] != "control"]
    return df[df["arm"] == name]


def diff_in_means(y_t, y_c, alpha):
    """Difference in means (treatment - comparison) with a Welch standard error
    (each group keeps its own SD), 95% CI, two-sided p-value, and relative lift.
    For 0/1 outcomes this is the usual difference in proportions."""
    m_t, m_c = y_t.mean(), y_c.mean()
    se_t2 = y_t.var() / len(y_t)
    se_c2 = y_c.var() / len(y_c)
    diff = m_t - m_c
    se = np.sqrt(se_t2 + se_c2)
    z = stats.norm.ppf(1 - alpha / 2)
    p = 2 * stats.norm.sf(abs(diff / se))

    #relative lift = m_t / m_c - 1; CI on the log scale (delta method)
    log_ratio = np.log(m_t / m_c)
    se_log = np.sqrt(se_t2 / m_t**2 + se_c2 / m_c**2)

    return {
        "n_treat": len(y_t), "n_comparison": len(y_c),
        "mean_treat": m_t, "mean_comparison": m_c,
        "lift": diff, "se": se,
        "ci_low": diff - z * se, "ci_high": diff + z * se,
        "p_value": p,
        "relative_lift": m_t / m_c - 1,
        "relative_ci_low": np.exp(log_ratio - z * se_log) - 1,
        "relative_ci_high": np.exp(log_ratio + z * se_log) - 1,
    }

# %% load & inspect data
## ---------------------------
## load & inspect data
## ---------------------------

hillstrom = pd.read_parquet(PROCESSED_DIR / "hillstrom_clean.parquet")

#check
print(hillstrom.shape)
print(hillstrom.groupby("arm", observed=True)[outcomes].mean())

# %% Part 1 - Lift by Arm and Outcome
## -----------------------------------------------------------------------------
## Part 1 - Lift by Arm and Outcome
## -----------------------------------------------------------------------------

rows = []
for treat, comp, role in comparisons:
    df_t = get_group(hillstrom, treat)
    df_c = get_group(hillstrom, comp)
    for outcome in outcomes:
        res = diff_in_means(df_t[outcome], df_c[outcome], alpha)
        rows.append({"comparison": f"{treat} vs {comp}", "role": role,
                     "outcome": outcome, **res})

lift = pd.DataFrame(rows)

#multiple comparisons: two primary comparisons per outcome (mens, womens vs
#control). Holm adjustment within each outcome, primary rows only.
lift["p_holm"] = np.nan
for outcome in outcomes:
    keep = (lift["role"] == "primary") & (lift["outcome"] == outcome)
    lift.loc[keep, "p_holm"] = multipletests(lift.loc[keep, "p_value"],
                                             method="holm")[1]

lift["significant"] = lift["p_value"] < alpha

print(lift[["comparison", "outcome", "mean_treat", "mean_comparison", "lift",
            "ci_low", "ci_high", "p_value", "p_holm", "relative_lift"]].round(4))

# %% Part 2.1 - Robustness: Regression-Adjusted Lift
## -----------------------------------------------------------------------------
## Part 2.1 - Robustness: Regression-Adjusted Lift
## -----------------------------------------------------------------------------

#same comparison, adjusting for pre-treatment covariates (like ANCOVA, or what
#tech teams call CUPED). Randomization means the estimate should barely move,
#but the SE should shrink a little because covariates explain some outcome noise.
#robust (HC2) standard errors, since outcomes are 0/1 or very skewed.
formula_rhs = ("C(arm, Treatment('control')) + recency + history + bought_mens"
               " + bought_womens + newbie + C(area) + C(channel)")

adj_rows = []
for outcome in outcomes:
    fit = smf.ols(f"{outcome} ~ {formula_rhs}", data=hillstrom).fit(cov_type="HC2")
    for arm in ["mens", "womens"]:
        term = f"C(arm, Treatment('control'))[T.{arm}]"
        ci = fit.conf_int(alpha=alpha).loc[term]
        unadj = lift[(lift["comparison"] == f"{arm} vs control")
                     & (lift["outcome"] == outcome)].iloc[0]
        adj_rows.append({
            "comparison": f"{arm} vs control", "outcome": outcome,
            "lift_unadjusted": unadj["lift"], "se_unadjusted": unadj["se"],
            "lift_adjusted": fit.params[term], "se_adjusted": fit.bse[term],
            "ci_low_adjusted": ci[0], "ci_high_adjusted": ci[1],
            "p_adjusted": fit.pvalues[term],
            "se_reduction": 1 - fit.bse[term] / unadj["se"],
        })

lift_adjusted = pd.DataFrame(adj_rows)

print(lift_adjusted.round(4))

# %% Part 2.2 - Robustness: Bootstrap CI for Spend
## -----------------------------------------------------------------------------
## Part 2.2 - Robustness: Bootstrap CI for Spend
## -----------------------------------------------------------------------------

#spend is 99% zeros with a long tail, so check the normal-approximation CI
#against a percentile bootstrap (resample customers within each arm).
rng = np.random.default_rng(seed)
n_boot = 2000

boot_rows = []
spend_control = get_group(hillstrom, "control")["spend"].to_numpy()
for arm in ["mens", "womens"]:
    spend_treat = get_group(hillstrom, arm)["spend"].to_numpy()
    boot_diffs = np.empty(n_boot)
    for b in range(n_boot):
        boot_diffs[b] = (rng.choice(spend_treat, len(spend_treat)).mean()
                         - rng.choice(spend_control, len(spend_control)).mean())
    normal = lift[(lift["comparison"] == f"{arm} vs control")
                  & (lift["outcome"] == "spend")].iloc[0]
    boot_rows.append({
        "comparison": f"{arm} vs control",
        "lift": normal["lift"],
        "normal_ci_low": normal["ci_low"], "normal_ci_high": normal["ci_high"],
        "boot_ci_low": np.quantile(boot_diffs, alpha / 2),
        "boot_ci_high": np.quantile(boot_diffs, 1 - alpha / 2),
        "n_boot": n_boot,
    })

spend_bootstrap = pd.DataFrame(boot_rows)

print(spend_bootstrap.round(4))

# %% Part 3 - Practical Significance (cost and margin from config.yaml)
## -----------------------------------------------------------------------------
## Part 3 - Practical Significance (cost and margin from config.yaml)
## -----------------------------------------------------------------------------

#an email pays for itself if extra spend per customer x margin > cost per email
#  break-even lift = cost / margin
#judge the spend CI against that line:
#  whole CI above break-even -> profitable
#  whole CI below break-even -> not profitable
#  CI straddles break-even   -> uncertain (keep testing)


def classify(ci_low, ci_high, bar):
    if ci_low > bar:
        return "profitable"
    if ci_high < bar:
        return "not profitable"
    return "uncertain"


#3.1 base case
spend_rows = lift[(lift["outcome"] == "spend") & (lift["comparison"] != "mens vs womens")]

practical = pd.DataFrame({
    "comparison": spend_rows["comparison"].values,
    "spend_lift": spend_rows["lift"].values,
    "ci_low": spend_rows["ci_low"].values,
    "ci_high": spend_rows["ci_high"].values,
    "cost_per_email": cost,
    "margin": margin,
    "break_even_lift": break_even,
})
#profit per 1,000 emails = 1,000 x (spend lift x margin - cost), with its CI
for col, src in [("profit_per_1000", "spend_lift"), ("profit_ci_low", "ci_low"),
                 ("profit_ci_high", "ci_high")]:
    practical[col] = 1000 * (practical[src] * margin - cost)
practical["call"] = [classify(lo, hi, break_even)
                     for lo, hi in zip(practical["ci_low"], practical["ci_high"])]

print(practical.round(3))

#3.2 sensitivity: does the call change under other cost and margin assumptions?
sens_rows = []
for c in [config["cost_per_email_range"][0], cost, config["cost_per_email_range"][1]]:
    for m in [config["margin_range"][0], margin, config["margin_range"][1]]:
        bar = c / m
        for _, r in practical.iterrows():
            sens_rows.append({
                "comparison": r["comparison"], "cost_per_email": c, "margin": m,
                "break_even_lift": bar,
                "profit_per_1000": 1000 * (r["spend_lift"] * m - c),
                "call": classify(r["ci_low"], r["ci_high"], bar),
            })

sensitivity = pd.DataFrame(sens_rows)

print(sensitivity.round(3))
print(sensitivity.groupby("comparison")["call"].value_counts())

# %% Part 4 - Save Results
## -----------------------------------------------------------------------------
## Part 4 - Save Results
## -----------------------------------------------------------------------------

write_tab(lift, "lift", tables_file)
write_tab(lift_adjusted, "adjusted", tables_file)
write_tab(spend_bootstrap, "spend_bootstrap", tables_file)
write_tab(practical, "practical", tables_file)
write_tab(sensitivity, "sensitivity", tables_file)

## -----------------------------------------------------------------------------
## END SCRIPT
## -----------------------------------------------------------------------------

# %%
