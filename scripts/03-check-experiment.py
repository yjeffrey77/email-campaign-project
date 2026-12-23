################################################################################
##
## [ PROJ ] < Hillstrom Email Experiment and Uplift Targeting >
## [ FILE ] < 03-check-experiment.py >
## [ AUTH ] < Jeffrey Yo >
## [ INIT ] < 12/22/26 >
##
################################################################################

#Goal: Checks the randomization (sample ratio, covariate balance) and computes
#power and the minimum detectable effect (MDE). No treatment effects here.

################################################################################

# %% libraries
## ---------------------------
## libraries
## ---------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

# %% directory paths
## ---------------------------
## directory paths
## ---------------------------
from hillstrom.paths import PROCESSED_DIR, FIGURES_DIR
from hillstrom.tables import start_workbook, write_tab

#tables from this script go to one workbook, one tab each (rebuilt every run)
tables_file = start_workbook("03-check-experiment.xlsx")
from hillstrom.config import load_config
from hillstrom.plotting import ARM_COLORS, escape_dollars, set_theme

check_fig_dir = FIGURES_DIR / "checks"
check_fig_dir.mkdir(parents=True, exist_ok=True)

set_theme()

config = load_config()
alpha = config["alpha"]
power = config["power"]

# %% helper functions
## ---------------------------
## helper functions
## ---------------------------

arms = ["control", "mens", "womens"]
treat_arms = ["mens", "womens"]


def smd(x_treat, x_control):
    """Standardized mean difference: (mean_t - mean_c) / pooled SD.
    Rule of thumb: |SMD| < 0.1 means the groups are balanced on that variable."""
    pooled_sd = np.sqrt((x_treat.var() + x_control.var()) / 2)
    return (x_treat.mean() - x_control.mean()) / pooled_sd


def se_diff(sd_treat, sd_control, n_treat, n_control):
    """Standard error of a difference in means between two independent groups."""
    return np.sqrt(sd_treat**2 / n_treat + sd_control**2 / n_control)


def mde_from_se(se, alpha, power):
    """Smallest true difference the test detects with the given power
    (two-sided z-test): MDE = (z_{1-alpha/2} + z_{power}) * SE."""
    return (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se


def power_at(effect, se, alpha):
    """Chance the test is significant if the true difference equals `effect`."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    return stats.norm.cdf(effect / se - z_alpha) + stats.norm.cdf(-effect / se - z_alpha)

# %% load & inspect data
## ---------------------------
## load & inspect data
## ---------------------------

hillstrom = pd.read_parquet(PROCESSED_DIR / "hillstrom_clean.parquet")

#check
print(hillstrom.shape)
print(hillstrom["arm"].value_counts(sort=False))

#pre-treatment covariates to check for balance
#(categories become 0/1 dummies, keeping every level so each one gets checked)
covariates = pd.get_dummies(
    hillstrom[["recency", "history", "bought_mens", "bought_womens", "newbie",
               "area", "channel", "history_segment"]],
    columns=["area", "channel", "history_segment"], dtype=int,
)

print(covariates.columns.tolist())

# %% Part 1 - Sample Ratio Mismatch Test
## -----------------------------------------------------------------------------
## Part 1 - Sample Ratio Mismatch Test
## -----------------------------------------------------------------------------

#the design split customers 1/3 : 1/3 : 1/3. Did we get that?
#a chi-square goodness-of-fit test compares observed to expected counts.
#industry convention: only treat p < 0.001 as a real mismatch (an SRM usually
#signals a bug in assignment or logging, not chance).
observed = hillstrom["arm"].value_counts(sort=False).reindex(arms)
expected = np.repeat(len(hillstrom) / 3, 3)

srm_chi2, srm_p = stats.chisquare(observed, expected)

srm_table = pd.DataFrame({
    "arm": arms,
    "observed": observed.values,
    "expected": expected,
    "observed_share": observed.values / observed.sum(),
})
srm_result = pd.DataFrame([{
    "test": "chi-square goodness of fit (equal split)",
    "chi2": srm_chi2,
    "df": len(arms) - 1,
    "p_value": srm_p,
    "srm_flag (p < 0.001)": srm_p < 0.001,
}])

print(srm_table)
print(srm_result)

# %% Part 2.1 - Covariate Balance (standardized mean differences)
## -----------------------------------------------------------------------------
## Part 2.1 - Covariate Balance (standardized mean differences)
## -----------------------------------------------------------------------------

#compare each email arm to control on every covariate
rows = []
for var in covariates.columns:
    row = {"variable": var}
    x_control = covariates.loc[hillstrom["arm"] == "control", var]
    row["mean_control"] = x_control.mean()
    for arm in treat_arms:
        x_treat = covariates.loc[hillstrom["arm"] == arm, var]
        row[f"mean_{arm}"] = x_treat.mean()
        row[f"smd_{arm}"] = smd(x_treat, x_control)
    rows.append(row)

balance = pd.DataFrame(rows)
balance["max_abs_smd"] = balance[["smd_mens", "smd_womens"]].abs().max(axis=1)
balance["balanced (|smd| < 0.1)"] = balance["max_abs_smd"] < 0.1

print(balance.round(3))
print(f'largest |SMD|: {balance["max_abs_smd"].max():.3f}')

#love plot: one dot per covariate per email arm
balance_plot = balance.sort_values("max_abs_smd")

fig, ax = plt.subplots(figsize=(7, 8))
for arm in treat_arms:
    ax.scatter(balance_plot[f"smd_{arm}"], escape_dollars(balance_plot["variable"]),
               color=ARM_COLORS[arm], label=f"{arm} vs control", s=40, zorder=3)
ax.axvline(0, color="#666666", linewidth=1)
for x in [-0.1, 0.1]:
    ax.axvline(x, color="#999999", linewidth=1, linestyle="--")
ax.set_xlim(-0.15, 0.15)
ax.set_xlabel("standardized mean difference (dashed lines = ±0.1)")
ax.set_title("Covariate balance: each email arm vs control")
ax.legend(loc="lower right")
fig.savefig(check_fig_dir / "03-balance-love-plot.png")
plt.show()

# %% Part 2.2 - Covariate Balance (joint test)
## -----------------------------------------------------------------------------
## Part 2.2 - Covariate Balance (joint test)
## -----------------------------------------------------------------------------

#checking ~20 covariates one at a time will flag some by chance.
#joint test: can the covariates predict which arm a customer was in?
#logistic regression of arm (email vs control) on all covariates, then a
#likelihood-ratio test against an intercept-only model. Under good
#randomization the covariates should predict nothing (large p-value).
#(one dummy per category dropped here to avoid perfect collinearity)
covariates_model = pd.get_dummies(
    hillstrom[["recency", "history", "bought_mens", "bought_womens", "newbie",
               "area", "channel"]],
    columns=["area", "channel"], drop_first=True, dtype=int,
)

joint_rows = []
for arm in treat_arms:
    keep = hillstrom["arm"].isin(["control", arm])
    y = (hillstrom.loc[keep, "arm"] == arm).astype(int)
    X = sm.add_constant(covariates_model.loc[keep])
    fit = sm.Logit(y, X).fit(disp=0)
    joint_rows.append({
        "comparison": f"{arm} vs control",
        "n": int(keep.sum()),
        "lr_chi2": fit.llr,
        "df": int(fit.df_model),
        "p_value": fit.llr_pvalue,
        "pseudo_r2": fit.prsquared,
    })

balance_joint = pd.DataFrame(joint_rows)

print(balance_joint)

# %% Part 3 - Power and Minimum Detectable Effect
## -----------------------------------------------------------------------------
## Part 3 - Power and Minimum Detectable Effect
## -----------------------------------------------------------------------------

#the sample is already fixed, so the useful question is: what is the SMALLEST
#effect this experiment could reliably detect (80% power)? Uses only the control
#arm's baseline rates, never the treatment results.
#(do not compute "observed power" from the observed effect: it adds nothing
#beyond the p-value)
#two email arms are each compared to control, so also show a Bonferroni
#version (alpha / 2) as a stricter check.

#before seeing results, both arms are assumed to have the CONTROL arm's spread:
#  binary outcome: SD = sqrt(p * (1 - p)) at the control rate p
#  spend:          SD = the control arm's SD of spend
#SE   = standard error of the treatment - control difference
#ci_halfwidth = 1.96 * SE: expected +/- width of the 95% confidence interval
#               (the real intervals in 04 use each arm's own SD, so will differ)
#for spend, also: break-even lift (cost_per_email / margin from config.yaml)
#and the chance the test would be significant if the true lift were break-even

n_control = int((hillstrom["arm"] == "control").sum())
control = hillstrom[hillstrom["arm"] == "control"]
break_even = config["cost_per_email"] / config["margin_per_dollar_spent"]

mde_rows = []
for arm in treat_arms:
    n_treat = int((hillstrom["arm"] == arm).sum())
    for a, a_label in [(alpha, "alpha"), (alpha / 2, "bonferroni")]:
        for outcome in ["visit", "conversion", "spend"]:
            baseline = control[outcome].mean()
            if outcome == "spend":
                sd = control["spend"].std()
            else:
                sd = np.sqrt(baseline * (1 - baseline))
            se = se_diff(sd, sd, n_treat, n_control)
            mde = mde_from_se(se, a, power)
            row = {
                "comparison": f"{arm} vs control", "outcome": outcome,
                "alpha_rule": a_label, "alpha": a, "power": power,
                "n_treat": n_treat, "n_control": n_control,
                "control_baseline": baseline,
                "control_sd": sd,
                "se": se,
                "ci_halfwidth": stats.norm.ppf(1 - a / 2) * se,
                "mde_absolute": mde,
                "mde_relative": mde / baseline,
                "break_even_lift": np.nan,
                "power_at_break_even": np.nan,
            }
            if outcome == "spend":
                row["break_even_lift"] = break_even
                row["power_at_break_even"] = power_at(break_even, se, a)
            mde_rows.append(row)

mde_table = pd.DataFrame(mde_rows)

print(mde_table.round(4))

#cross-check the hand formula with statsmodels (Cohen's h for proportions):
#solve for the effect size at our n, then convert back to a treatment rate.
p_c = control["visit"].mean()
n_treat = int((hillstrom["arm"] == "mens").sum())
h = NormalIndPower().solve_power(nobs1=n_treat, ratio=n_control / n_treat,
                                 alpha=alpha, power=power, alternative="two-sided")
#invert Cohen's h: h = 2*asin(sqrt(p_t)) - 2*asin(sqrt(p_c))
p_t = np.sin(np.arcsin(np.sqrt(p_c)) + h / 2) ** 2
print(f"visit MDE, mens vs control: formula {mde_table.iloc[0]['mde_absolute']:.4f}, "
      f"statsmodels {p_t - p_c:.4f}")
print(f"(check) Cohen's h at that difference: {proportion_effectsize(p_t, p_c):.4f}")

# %% Part 4 - Save Diagnostics
## -----------------------------------------------------------------------------
## Part 4 - Save Diagnostics
## -----------------------------------------------------------------------------

write_tab(srm_table, "srm_counts", tables_file)
write_tab(srm_result, "srm_test", tables_file)
write_tab(balance, "balance_smd", tables_file)
write_tab(balance_joint, "balance_joint_test", tables_file)
write_tab(mde_table, "power_mde", tables_file)

## -----------------------------------------------------------------------------
## END SCRIPT
## -----------------------------------------------------------------------------

# %%
