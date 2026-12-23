################################################################################
##
## [ PROJ ] < Hillstrom Email Experiment and Uplift Targeting >
## [ FILE ] < 06-make-figures.py >
## [ AUTH ] < Jeffrey Yo >
## [ INIT ] < 12/23/26 >
##
################################################################################

#Goal: Draws the final figures for the memo and report from saved outputs
#(the 04 and 05 workbooks). No data loading or model fitting here.

################################################################################

# %% libraries
## ---------------------------
## libraries
## ---------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %% directory paths
## ---------------------------
## directory paths
## ---------------------------
from hillstrom.paths import TABLES_DIR, FIGURES_DIR
from hillstrom.plotting import ARM_COLORS, set_theme

memo_fig_dir = FIGURES_DIR / "memo"
memo_fig_dir.mkdir(parents=True, exist_ok=True)

set_theme()

# %% helper functions
## ---------------------------
## helper functions
## ---------------------------

ARM_LABEL = {"mens": "Men's email", "womens": "Women's email"}
GRAY = "#999999"
TEXT = "#191919"
SUBTLE = "#666666"


def save_fig(fig, name):
    """Save to outputs/figures/memo and show in the Interactive Window."""
    fig.savefig(memo_fig_dir / f"{name}.png")
    plt.show()


def add_source(fig, text):
    """Small source / note line under a figure."""
    fig.text(0.01, -0.02, text, fontsize=8.5, color=SUBTLE, ha="left", va="top")

# %% load & inspect data
## ---------------------------
## load & inspect data
## ---------------------------

lift_tabs = pd.read_excel(TABLES_DIR / "04-estimate-lift.xlsx", sheet_name=None)
uplift_tabs = pd.read_excel(TABLES_DIR / "05-fit-uplift-models.xlsx", sheet_name=None)

lift = lift_tabs["lift"]
practical = lift_tabs["practical"]
rules = uplift_tabs["targeting_rules"]
qini = uplift_tabs["qini_curve_points"]
who = uplift_tabs["who_benefits"]

#check
print(lift[["comparison", "outcome", "lift", "ci_low", "ci_high"]].round(4))
print(rules[["rule", "profit_per_1000"]].round(1))

break_even = practical["break_even_lift"].iloc[0]

# %% Part 1 - Lift with CIs (each email vs no email)
## -----------------------------------------------------------------------------
## Part 1 - Lift with CIs (each email vs no email)
## -----------------------------------------------------------------------------

panels = [("visit", "Visit rate", 100, "percentage points"),
          ("conversion", "Conversion rate", 100, "percentage points"),
          ("spend", "Spend per customer", 1, "dollars")]
arms = ["mens", "womens"]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, (outcome, title, scale, unit) in zip(axes, panels):
    for i, arm in enumerate(arms):
        r = lift[(lift["comparison"] == f"{arm} vs control")
                 & (lift["outcome"] == outcome)].iloc[0]
        y = len(arms) - 1 - i
        ax.plot([r["ci_low"] * scale, r["ci_high"] * scale], [y, y],
                color=ARM_COLORS[arm], linewidth=2.5, solid_capstyle="round")
        ax.scatter(r["lift"] * scale, y, color=ARM_COLORS[arm], s=70, zorder=3,
                   edgecolor="white", linewidth=1.5)
        label = (f'+{r["lift"] * scale:.1f} pts' if unit != "dollars"
                 else f'+${r["lift"]:.2f}')
        ax.annotate(label, (r["lift"] * scale, y), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax.axvline(0, color=SUBTLE, linewidth=1)
    if outcome == "spend":
        ax.axvline(break_even, color=GRAY, linewidth=1, linestyle="--")
        ax.annotate(f"break-even\n${break_even:.2f}", (break_even, 1.45),
                    xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color=SUBTLE, va="top")
    ax.set_yticks(range(len(arms)), [ARM_LABEL[a] for a in reversed(arms)])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(left=min(0, ax.get_xlim()[0]))
    ax.set_title(title)
    ax.set_xlabel(f"lift vs no email ({unit})")
    ax.grid(axis="y", visible=False)
fig.suptitle("Both emails raised visits, conversions and spend; the men's email by more",
             fontweight="bold", x=0.01, ha="left")
fig.tight_layout()
add_source(fig, "Difference in means vs the no-email group, with 95% confidence intervals. "
                "n = about 21,300 customers per arm. Source: 04-estimate-lift.xlsx")
save_fig(fig, "fig1-lift-by-email")

# %% Part 2 - Profit by Targeting Rule
## -----------------------------------------------------------------------------
## Part 2 - Profit by Targeting Rule
## -----------------------------------------------------------------------------

rule_labels = {
    "email no one": "Email no one",
    "everyone: womens email": "Women's email to everyone",
    "everyone: mens email": "Men's email to everyone",
    "mens email if profitable (T-learner)": "Men's email, model-targeted (T)",
    "mens email if profitable (X-learner)": "Men's email, model-targeted (X)",
    "best email per customer (T-learner)": "Best email per customer (T)",
    "best email per customer (X-learner)": "Best email per customer (X)",
}
plot_rules = rules.copy()
plot_rules["label"] = plot_rules["rule"].map(rule_labels)
plot_rules = plot_rules.sort_values("profit_per_1000")

fig, ax = plt.subplots(figsize=(9, 4.2))
for y, (_, r) in enumerate(plot_rules.iterrows()):
    highlight = r["rule"] == "everyone: mens email"
    color = ARM_COLORS["mens"] if highlight else GRAY
    ax.plot([1000 * r["profit_ci_low"], 1000 * r["profit_ci_high"]], [y, y],
            color=color, linewidth=2.5, solid_capstyle="round", alpha=1 if highlight else 0.7)
    ax.scatter(1000 * r["profit_per_customer"], y, color=color, s=60, zorder=3,
               edgecolor="white", linewidth=1.5)
    ax.annotate(f'${r["profit_per_1000"]:,.0f}', (1000 * r["profit_ci_high"], y),
                xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=TEXT, fontweight="bold" if highlight else "normal")
ax.set_yticks(range(len(plot_rules)), plot_rules["label"])
ax.set_xlabel("profit per 1,000 customers ($): margin x spend - email cost")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
fig.suptitle("Sending the men's email to everyone earns as much as any targeted rule",
             fontweight="bold", x=0.01, ha="left")
fig.tight_layout()
add_source(fig, "Out-of-fold estimates on all 64,000 customers, 95% bootstrap CIs. "
                "Assumes $0.01 per email and a 35% margin. Source: 05-fit-uplift-models.xlsx")
save_fig(fig, "fig2-profit-by-rule")

# %% Part 3 - Qini Curves (visit, X-learner)
## -----------------------------------------------------------------------------
## Part 3 - Qini Curves (visit, X-learner)
## -----------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 4.6))
for arm in arms:
    s = qini[(qini["comparison"] == f"{arm} vs control") & (qini["outcome"] == "visit")
             & (qini["learner"] == "X-learner")]
    ax.plot(s["share_targeted"], s["qini"], color=ARM_COLORS[arm])
    ax.plot(s["share_targeted"], s["random"], color=ARM_COLORS[arm],
            linestyle="--", linewidth=1.2)
    if arm == "womens":
        ax.fill_between(s["share_targeted"], s["random"], s["qini"],
                        color=ARM_COLORS[arm], alpha=0.15)
    end = s.iloc[-1]
    ax.annotate(ARM_LABEL[arm], (end["share_targeted"], end["qini"]),
                xytext=(6, 0), textcoords="offset points", va="center",
                color=TEXT, fontsize=9)
s = qini[(qini["comparison"] == "womens vs control") & (qini["outcome"] == "visit")
         & (qini["learner"] == "X-learner")]
half = s.iloc[(s["share_targeted"] - 0.5).abs().argmin()]
share_captured = half["qini"] / s["qini"].iloc[-1]
ax.annotate(f"women's email: top half of customers\nholds {share_captured:.0%} of its extra visits",
            (half["share_targeted"], half["qini"]), xytext=(0.55, 300),
            fontsize=9, color=TEXT, arrowprops=dict(arrowstyle="->", color=SUBTLE))
ax.set_xlim(0, 1.15)
ax.set_xlabel("share of customers emailed, highest predicted uplift first")
ax.set_ylabel("incremental visits")
fig.suptitle("Uplift targeting helps the women's email, not the men's",
             fontweight="bold", x=0.01, ha="left")
fig.tight_layout()
add_source(fig, "Solid = ranked by X-learner predicted uplift; dashed = random order. "
                "Out-of-fold predictions. Source: 05-fit-uplift-models.xlsx")
save_fig(fig, "fig3-qini-visit")

# %% Part 4 - Who Each Email Moves (by purchase history)
## -----------------------------------------------------------------------------
## Part 4 - Who Each Email Moves (by purchase history)
## -----------------------------------------------------------------------------

order = ["mens only", "womens only", "both"]
labels = {"mens only": "Bought men's only", "womens only": "Bought women's only",
          "both": "Bought both"}
w = who[who["variable"] == "purchase_type"].set_index("level").loc[order]

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(order))
width = 0.36
for j, arm in enumerate(arms):
    vals = 100 * w[f"{arm}_visit"].to_numpy()
    bars = ax.bar(x + (j - 0.5) * width, vals, width=width - 0.04,
                  color=ARM_COLORS[arm], label=ARM_LABEL[arm])
    for b, v in zip(bars, vals):
        ax.annotate(f"+{v:.1f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=9, color=TEXT)
ax.set_xticks(x, [f"{labels[o]}\n(n = {int(w.loc[o, 'n']):,})" for o in order])
ax.set_ylabel("predicted lift in visit rate (points)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
fig.suptitle("The women's email barely moves customers who only buy men's items",
             fontweight="bold", x=0.01, ha="left")
fig.tight_layout()
add_source(fig, "Average X-learner predicted uplift, out-of-fold. Groups were set from "
                "purchase history before modeling. Source: 05-fit-uplift-models.xlsx")
save_fig(fig, "fig4-uplift-by-purchase-history")

## -----------------------------------------------------------------------------
## END SCRIPT
## -----------------------------------------------------------------------------

# %%
