################################################################################
##
## [ PROJ ] < Hillstrom Email Experiment and Uplift Targeting >
## [ FILE ] < 02-explore-data.py >
## [ AUTH ] < Jeffrey Yo >
## [ INIT ] < 12/22/26 >
##
################################################################################

#Goal: Describes customers, outcomes and arms before any estimation.
#Everything here is EXPLORATORY. Formal balance tests are in 03, effects in 04.

################################################################################

# %% libraries
## ---------------------------
## libraries
## ---------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

# %% directory paths
## ---------------------------
## directory paths
## ---------------------------
from hillstrom.paths import PROCESSED_DIR, FIGURES_DIR
from hillstrom.tables import start_workbook, write_tab

#tables from this script go to one workbook, one tab each (rebuilt every run)
tables_file = start_workbook("02-explore-data.xlsx")
from hillstrom.plotting import (ARM_COLORS, MAIN_COLOR, DIVERGING, DOLLARS,
                                escape_dollars, set_theme)

eda_fig_dir = FIGURES_DIR / "eda"
eda_fig_dir.mkdir(parents=True, exist_ok=True)

set_theme()

# %% helper functions
## ---------------------------
## helper functions
## ---------------------------

outcomes = ["visit", "conversion", "spend"]
arms = ["control", "mens", "womens"]


def save_fig(fig, name):
    """Save a figure to outputs/figures/eda and show it in the Interactive Window."""
    fig.savefig(eda_fig_dir / f"{name}.png")
    plt.show()


def rate_by(df, group, by_arm=False):
    """Mean of each outcome (and n) by a grouping variable, optionally split by arm."""
    keys = [group, "arm"] if by_arm else [group]
    tbl = (df.groupby(keys, observed=True)
             .agg(n=("visit", "size"),
                  visit=("visit", "mean"),
                  conversion=("conversion", "mean"),
                  spend=("spend", "mean"))
             .reset_index())
    tbl = tbl.rename(columns={group: "level"})
    tbl.insert(0, "variable", group)
    tbl["level"] = tbl["level"].astype(str)
    return tbl


def plot_rates(tbl, outcome, title, by_arm=False, ax=None):
    """Line-and-point plot of an outcome rate across a variable's levels."""
    ax = ax or plt.gca()
    if by_arm:
        for arm in arms:
            sub = tbl[tbl["arm"] == arm]
            ax.plot(escape_dollars(sub["level"]), sub[outcome], marker="o",
                    color=ARM_COLORS[arm], label=arm)
    else:
        ax.plot(escape_dollars(tbl["level"]), tbl[outcome], marker="o",
                color=MAIN_COLOR)
    ax.set_title(title)
    ax.set_ylabel(f"{outcome} rate" if outcome != "spend" else "mean spend ($)")
    ax.tick_params(axis="x", rotation=45)
    ax.set_ylim(bottom=0)
    return ax

# %% load & inspect data
## ---------------------------
## load & inspect data
## ---------------------------

hillstrom = pd.read_parquet(PROCESSED_DIR / "hillstrom_clean.parquet")

#check
print(hillstrom.shape)
print(hillstrom.dtypes)

#history deciles for the binned plots (10 equal-size groups)
#(many customers sit at the $29.99 minimum, so rank first to break ties)
hillstrom["history_decile"] = pd.qcut(hillstrom["history"].rank(method="first"),
                                      10, labels=False) + 1

#variables to describe
num_vars = ["recency", "history"]
bin_vars = ["bought_mens", "bought_womens", "newbie"]
cat_vars = ["history_segment", "area", "channel"]

# %% Part 1 - Descriptives (overall and by arm)
## -----------------------------------------------------------------------------
## Part 1 - Descriptives (overall and by arm)
## -----------------------------------------------------------------------------

#1.1 numeric variables: full summary, overall
desc_numeric = hillstrom[num_vars + bin_vars + outcomes].describe().T.reset_index()
desc_numeric = desc_numeric.rename(columns={"index": "variable"})

print(desc_numeric)

#1.2 means / shares by arm, one row per variable (or category level)
#(numeric and 0/1 variables -> mean; categories -> share of customers in each level)
rows = []
for var in num_vars + bin_vars + outcomes:
    row = {"variable": var, "level": "mean", "overall": hillstrom[var].mean()}
    for arm in arms:
        row[arm] = hillstrom.loc[hillstrom["arm"] == arm, var].mean()
    rows.append(row)

for var in cat_vars:
    overall_share = hillstrom[var].value_counts(normalize=True, sort=False)
    arm_share = pd.crosstab(hillstrom[var], hillstrom["arm"], normalize="columns")
    for level in overall_share.index:
        row = {"variable": var, "level": str(level),
               "overall": overall_share[level]}
        for arm in arms:
            row[arm] = arm_share.loc[level, arm]
        rows.append(row)

desc_by_arm = pd.DataFrame(rows)

print(desc_by_arm.round(3))

# %% Part 2 - Outcome Distributions
## -----------------------------------------------------------------------------
## Part 2 - Outcome Distributions
## -----------------------------------------------------------------------------

#2.1 how rare is each outcome? (overall, not by arm)
converters = hillstrom[hillstrom["conversion"] == 1]

outcome_summary = pd.DataFrame([
    {"measure": "visit rate", "value": hillstrom["visit"].mean()},
    {"measure": "conversion rate", "value": hillstrom["conversion"].mean()},
    {"measure": "number of visits", "value": hillstrom["visit"].sum()},
    {"measure": "number of conversions", "value": hillstrom["conversion"].sum()},
    {"measure": "share with zero spend", "value": (hillstrom["spend"] == 0).mean()},
    {"measure": "mean spend, all customers", "value": hillstrom["spend"].mean()},
    {"measure": "mean spend, converters", "value": converters["spend"].mean()},
    {"measure": "median spend, converters", "value": converters["spend"].median()},
    {"measure": "max spend", "value": hillstrom["spend"].max()},
])

print(outcome_summary)

#2.2 spend among converters (log scale: spend is right-skewed)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(converters["spend"], bins=np.logspace(np.log10(converters["spend"].min()),
                                              np.log10(converters["spend"].max()), 30),
        color=MAIN_COLOR, edgecolor="white", linewidth=1)
ax.set_xscale("log")
ax.set_xticks([30, 50, 100, 200, 400])
ax.xaxis.set_major_formatter(DOLLARS)
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_title(f"Spend among converters (n = {len(converters):,})")
ax.set_xlabel("spend ($, log scale)")
ax.set_ylabel("customers")
save_fig(fig, "02-spend-converters")

#NOTE for the memo: decide the primary outcome here, before looking at effects.
#conversions are rare (see outcome_summary), so uplift on conversion is noisy;
#visit is the likely primary uplift outcome, spend the business-value outcome.

# %% Part 3 - Correlations Among Customer Features
## -----------------------------------------------------------------------------
## Part 3 - Correlations Among Customer Features
## -----------------------------------------------------------------------------

#3.1 correlation matrix (categories as 0/1 dummies; first level dropped)
feature_dummies = pd.get_dummies(
    hillstrom[num_vars + bin_vars + ["area", "channel"]],
    columns=["area", "channel"], drop_first=True, dtype=int,
)
corr = feature_dummies.corr()

print(corr.round(2))

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                fontsize=8, color="#191919")
fig.colorbar(im, ax=ax, shrink=0.8, label="correlation")
ax.set_title("Correlations among customer features")
save_fig(fig, "03-feature-correlations")

#3.2 overlap checks
#history vs history_segment: same information -> use only one in the models
history_by_segment = (hillstrom.groupby("history_segment", observed=True)["history"]
                      .agg(["min", "max", "count"]).reset_index())
print(history_by_segment)

#bought_mens vs bought_womens: how many bought both?
print(pd.crosstab(hillstrom["bought_mens"], hillstrom["bought_womens"], margins=True))

# %% Part 4 - Scatter and Binned Rate Plots (overall)
## -----------------------------------------------------------------------------
## Part 4 - Scatter and Binned Rate Plots (overall)
## -----------------------------------------------------------------------------

#4.1 history vs recency: the one scatter worth making
#(jitter recency so the 12 integer values don't stack; sample for readability)
rng = np.random.default_rng(2026)
sample = hillstrom.sample(5000, random_state=2026)

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(sample["recency"] + rng.uniform(-0.3, 0.3, len(sample)),
           sample["history"], s=8, alpha=0.3, color=MAIN_COLOR, linewidths=0)
ax.set_yscale("log")
ax.set_yticks([30, 100, 300, 1000, 3000])
ax.yaxis.set_major_formatter(DOLLARS)
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_title("Past spend by months since last purchase (5,000 sampled customers)")
ax.set_xlabel("recency (months)")
ax.set_ylabel("history ($, log scale)")
save_fig(fig, "04-history-vs-recency")

#4.2 outcome rates by each feature (all arms pooled)
group_vars = ["recency", "history_decile", "history_segment",
              "area", "channel", "newbie", "bought_mens", "bought_womens"]

rates_overall = pd.concat([rate_by(hillstrom, g) for g in group_vars],
                          ignore_index=True)

print(rates_overall.round(4))

for outcome in ["visit", "conversion"]:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, g in zip(axes.flat, group_vars):
        plot_rates(rates_overall[rates_overall["variable"] == g], outcome, g, ax=ax)
    fig.suptitle(f"{outcome} rate by customer feature (all arms pooled)",
                 fontweight="bold")
    fig.tight_layout()
    save_fig(fig, f"04-{outcome}-rate-by-feature")

# %% Part 5 - Outcome Rates by Feature and Arm
## -----------------------------------------------------------------------------
## Part 5 - Outcome Rates by Feature and Arm
## -----------------------------------------------------------------------------

#EXPLORATORY first look at whether the email works better for some customers.
#Do NOT pick uplift model features from whichever gaps look biggest here.

rates_by_arm = pd.concat([rate_by(hillstrom, g, by_arm=True) for g in group_vars],
                         ignore_index=True)

print(rates_by_arm.round(4))

for outcome in ["visit", "conversion"]:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, g in zip(axes.flat, group_vars):
        plot_rates(rates_by_arm[rates_by_arm["variable"] == g], outcome, g,
                   by_arm=True, ax=ax)
    fig.suptitle(f"{outcome} rate by customer feature and arm (exploratory)",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="arm", loc="upper center",
               ncol=3, bbox_to_anchor=(0.5, 0.96))
    save_fig(fig, f"05-{outcome}-rate-by-feature-arm")

# %% Part 6 - Group Sizes
## -----------------------------------------------------------------------------
## Part 6 - Group Sizes
## -----------------------------------------------------------------------------

#small groups -> noisy subgroup and uplift estimates
group_sizes = pd.concat([
    pd.crosstab(hillstrom[g], hillstrom["arm"], margins=True, margins_name="total")
      .reset_index().rename(columns={g: "level"}).assign(variable=g)
    for g in group_vars
], ignore_index=True)
group_sizes["level"] = group_sizes["level"].astype(str)
group_sizes = group_sizes[["variable", "level"] + arms + ["total"]]
group_sizes = group_sizes[group_sizes["level"] != "total"]

print(group_sizes)

#flag any feature level x arm cell with fewer than 500 customers
small_cells = group_sizes[(group_sizes[arms] < 500).any(axis=1)]
print(small_cells)

# %% Part 7 - Save Tables
## -----------------------------------------------------------------------------
## Part 7 - Save Tables
## -----------------------------------------------------------------------------

write_tab(desc_numeric, "desc_numeric", tables_file)
write_tab(desc_by_arm, "desc_by_arm", tables_file)
write_tab(outcome_summary, "outcomes", tables_file)
write_tab(corr.reset_index().rename(columns={"index": "variable"}), "correlations", tables_file)
write_tab(history_by_segment, "history_segments", tables_file)
write_tab(rates_overall, "rates_overall", tables_file)
write_tab(rates_by_arm, "rates_by_arm", tables_file)
write_tab(group_sizes, "group_sizes", tables_file)

## -----------------------------------------------------------------------------
## END SCRIPT
## -----------------------------------------------------------------------------

# %%
