################################################################################
##
## [ PROJ ] < Hillstrom Email Experiment and Uplift Targeting >
## [ FILE ] < 05-fit-uplift-models.py >
## [ AUTH ] < Jeffrey Yo >
## [ INIT ] < 12/23/26 >
##
################################################################################

#Goal: Fits T-learner and X-learner uplift models, scores them with Qini curves
#on held-out customers (5-fold cross-fitting), and compares targeting rules
#on profit.

################################################################################

# %% libraries
## ---------------------------
## libraries
## ---------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from sklift.metrics import qini_auc_score

# %% directory paths
## ---------------------------
## directory paths
## ---------------------------
from hillstrom.paths import PROCESSED_DIR, FIGURES_DIR
from hillstrom.tables import start_workbook, write_tab
from hillstrom.config import load_config
from hillstrom.plotting import ARM_COLORS, MAIN_COLOR, set_theme

#tables from this script go to one workbook, one tab each (rebuilt every run)
tables_file = start_workbook("05-fit-uplift-models.xlsx")

uplift_fig_dir = FIGURES_DIR / "uplift"
uplift_fig_dir.mkdir(parents=True, exist_ok=True)

set_theme()

config = load_config()
seed = config["seed"]
n_folds = config["n_folds"]
cost = config["cost_per_email"]
margin = config["margin_per_dollar_spent"]

# %% helper functions
## ---------------------------
## helper functions
## ---------------------------

treat_arms = ["mens", "womens"]

#outcomes modeled: visit = primary (most power); spend = drives profit
model_outcomes = {"visit": "binary", "spend": "continuous"}

#base learner settings: shallow, heavily regularized trees. Uplift signal is
#small relative to noise, so we want smooth predictions, not memorized noise.
gb_settings = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                   min_samples_leaf=200, l2_regularization=1.0,
                   random_state=seed)


def outcome_model(kind):
    """Model for E[Y | X]: classifier (probabilities) for 0/1, regressor otherwise."""
    if kind == "binary":
        return HistGradientBoostingClassifier(**gb_settings)
    return HistGradientBoostingRegressor(**gb_settings)


def predict_outcome(model, X):
    """Predicted mean outcome: P(Y = 1) for a classifier, E[Y] for a regressor."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def fit_t_learner(X_t, y_t, X_c, y_c, kind):
    """T-learner: one outcome model per group; uplift = mu1(x) - mu0(x)."""
    mu1 = outcome_model(kind).fit(X_t, y_t)
    mu0 = outcome_model(kind).fit(X_c, y_c)
    return lambda X: predict_outcome(mu1, X) - predict_outcome(mu0, X)


def fit_x_learner(X_t, y_t, X_c, y_c, kind):
    """X-learner (Kunzel et al. 2019):
    1. fit mu1 on treated, mu0 on control (same as the T-learner)
    2. imputed effects: treated  D1 = y - mu0(x)   (what they did vs. predicted no-email)
                        control  D0 = mu1(x) - y   (predicted email vs. what they did)
    3. fit tau1 on (X_t, D1) and tau0 on (X_c, D0)
    4. blend: tau(x) = g * tau0(x) + (1 - g) * tau1(x), g = share treated
       (randomized 50/50 within each comparison, so g is a constant ~0.5)"""
    mu1 = outcome_model(kind).fit(X_t, y_t)
    mu0 = outcome_model(kind).fit(X_c, y_c)
    d1 = y_t - predict_outcome(mu0, X_t)
    d0 = predict_outcome(mu1, X_c) - y_c
    tau1 = HistGradientBoostingRegressor(**gb_settings).fit(X_t, d1)
    tau0 = HistGradientBoostingRegressor(**gb_settings).fit(X_c, d0)
    g = len(y_t) / (len(y_t) + len(y_c))
    return lambda X: g * tau0.predict(X) + (1 - g) * tau1.predict(X)


def qini_curve_points(y, treat, uplift, n_points=101):
    """Qini curve: rank customers by predicted uplift (highest first). At each
    share targeted, incremental outcome = Y_treated - Y_control * (N_t / N_c),
    i.e. treated outcomes minus what the same number of controls produced.
    Random targeting is the straight line from 0 to the full-population value."""
    order = np.argsort(-uplift, kind="stable")
    y, treat = np.asarray(y)[order], np.asarray(treat)[order]
    cum_yt = np.cumsum(y * treat)
    cum_yc = np.cumsum(y * (1 - treat))
    cum_nt = np.cumsum(treat)
    cum_nc = np.cumsum(1 - treat)
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = cum_yt - np.where(cum_nc > 0, cum_yc * cum_nt / cum_nc, 0)
    n = len(y)
    idx = np.unique(np.linspace(0, n - 1, n_points).astype(int))
    share = (idx + 1) / n
    return pd.DataFrame({"share_targeted": np.r_[0, share],
                         "qini": np.r_[0, qini[idx]],
                         "random": np.r_[0, share * qini[-1]]})


def qini_coefficient(curve):
    """Area between the model's Qini curve and the random line (per customer).
    > 0: ranking beats random targeting. Same units as the outcome."""
    gap = curve["qini"] - curve["random"]
    return np.trapezoid(gap, curve["share_targeted"])

# %% load & inspect data
## ---------------------------
## load & inspect data
## ---------------------------

hillstrom = pd.read_parquet(PROCESSED_DIR / "hillstrom_clean.parquet")

#check
print(hillstrom.shape)

#features: every pre-treatment customer variable, chosen up front from
#business logic (not from the subgroup plots in 02). history_segment is left
#out because it repeats history.
X_all = pd.get_dummies(
    hillstrom[["recency", "history", "bought_mens", "bought_womens", "newbie",
               "area", "channel"]],
    columns=["area", "channel"], drop_first=True, dtype=int,
)
feature_names = X_all.columns.tolist()

print(feature_names)

# %% Part 1 - Cross-Fitting Folds
## -----------------------------------------------------------------------------
## Part 1 - Cross-Fitting Folds
## -----------------------------------------------------------------------------

#out-of-sample rule: a customer's predicted uplift always comes from models
#that never saw that customer. With 5-fold cross-fitting, models are trained on
#4/5 of customers and predict the remaining 1/5, five times over, so EVERY
#customer gets an honest out-of-sample prediction and all 64,000 can be used
#for evaluation. (A single 30% test set left ~6,400 per arm, too few for spend:
#the heavy tail made arm-level spend swing a lot between random splits.)
#stratify by arm x visit so every fold keeps the same arm shares and visit rates.
strata = hillstrom["arm"].astype(str) + "_" + hillstrom["visit"].astype(str)
folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
             .split(X_all, strata))

hillstrom["fold"] = -1
for k, (_, pred_idx) in enumerate(folds):
    hillstrom.iloc[pred_idx, hillstrom.columns.get_loc("fold")] = k + 1

fold_check = (hillstrom.groupby(["fold", "arm"], observed=True)
              .agg(n=("visit", "size"), visit=("visit", "mean"),
                   conversion=("conversion", "mean"), spend=("spend", "mean"))
              .reset_index())

print(fold_check.round(4))

#everything below evaluates on all customers, using out-of-fold predictions
test = hillstrom

# %% Part 2 - Fit T-Learner and X-Learner
## -----------------------------------------------------------------------------
## Part 2 - Fit T-Learner and X-Learner
## -----------------------------------------------------------------------------

#per fold: one model per (email arm vs control) x (outcome) x (learner) = 8,
#so 8 x 5 folds = 40 fits. Each fold's models predict only that fold's customers.
learners = {"T-learner": fit_t_learner, "X-learner": fit_x_learner}
predictions = {(arm, outcome, name): np.full(len(hillstrom), np.nan)
               for arm in treat_arms for outcome in model_outcomes for name in learners}

for k, (train_pos, pred_pos) in enumerate(folds):
    train = hillstrom.iloc[train_pos]
    X_train, X_pred = X_all.iloc[train_pos], X_all.iloc[pred_pos]
    for arm in treat_arms:
        is_t = (train["arm"] == arm).to_numpy()
        is_c = (train["arm"] == "control").to_numpy()
        for outcome, kind in model_outcomes.items():
            for name, fit_fn in learners.items():
                predict_uplift = fit_fn(X_train[is_t], train[outcome][is_t],
                                        X_train[is_c], train[outcome][is_c], kind)
                predictions[(arm, outcome, name)][pred_pos] = predict_uplift(X_pred)
    print(f"fold {k + 1} of {n_folds} done")

#check: every customer got a prediction from every model
assert all(~np.isnan(p).any() for p in predictions.values())

#summary of out-of-fold predicted uplift
pred_summary = pd.DataFrame([
    {"comparison": f"{arm} vs control", "outcome": outcome, "learner": name,
     "mean_predicted_uplift": p.mean(), "sd": p.std(),
     "p10": np.quantile(p, 0.1), "p90": np.quantile(p, 0.9),
     "share_negative": (p < 0).mean()}
    for (arm, outcome, name), p in predictions.items()
])

print(pred_summary.round(4))

# %% Part 3.1 - Qini Curves (out-of-fold)
## -----------------------------------------------------------------------------
## Part 3.1 - Qini Curves (out-of-fold)
## -----------------------------------------------------------------------------

qini_rows, qini_points = [], []
for (arm, outcome, name), pred in predictions.items():
    keep = test["arm"].isin(["control", arm]).to_numpy()
    y = test.loc[keep, outcome].to_numpy()
    treat = (test.loc[keep, "arm"] == arm).astype(int).to_numpy()
    uplift = pred[keep]

    curve = qini_curve_points(y, treat, uplift)
    qini_points.append(curve.assign(comparison=f"{arm} vs control",
                                    outcome=outcome, learner=name))
    row = {"comparison": f"{arm} vs control", "outcome": outcome, "learner": name,
           "n_customers": int(keep.sum()),
           "qini_coefficient": qini_coefficient(curve)}
    if outcome == "visit":
        #standard normalized Qini AUC from scikit-uplift (0 = random, 1 = perfect)
        row["sklift_qini_auc"] = qini_auc_score(y, uplift, treat)
    qini_rows.append(row)

qini_summary = pd.DataFrame(qini_rows)
qini_points = pd.concat(qini_points, ignore_index=True)

print(qini_summary.round(5))

#figure: Qini curves, one panel per comparison x outcome
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
learner_colors = {"T-learner": "#257de0", "X-learner": "#f47230"}
for ax, (arm, outcome) in zip(axes.flat, [(a, o) for o in model_outcomes for a in treat_arms]):
    sub = qini_points[(qini_points["comparison"] == f"{arm} vs control")
                      & (qini_points["outcome"] == outcome)]
    for name in learners:
        s = sub[sub["learner"] == name]
        ax.plot(s["share_targeted"], s["qini"], color=learner_colors[name], label=name)
    s = sub[sub["learner"] == "T-learner"]
    ax.plot(s["share_targeted"], s["random"], color="#999999", linestyle="--",
            linewidth=1.5, label="random targeting")
    ax.set_title(f"{arm} vs control: {outcome}")
    ax.set_xlabel("share of customers targeted (highest predicted uplift first)")
    ax.set_ylabel(f"incremental {'visits' if outcome == 'visit' else 'spend ($)'}")
axes.flat[0].legend()
fig.suptitle("Qini curves, out-of-fold predictions (all 64,000 customers)", fontweight="bold")
fig.tight_layout()
fig.savefig(uplift_fig_dir / "05-qini-curves.png")
plt.show()

# %% Part 3.2 - Actual Uplift by Predicted-Uplift Decile (out-of-fold)
## -----------------------------------------------------------------------------
## Part 3.2 - Actual Uplift by Predicted-Uplift Decile (out-of-fold)
## -----------------------------------------------------------------------------

#if a model ranks well, customers it scores highest should show the biggest
#ACTUAL treatment-control gap. Decile 1 = highest predicted uplift.
decile_rows = []
for (arm, outcome, name), pred in predictions.items():
    keep = test["arm"].isin(["control", arm]).to_numpy()
    df = test.loc[keep, ["arm", outcome]].copy()
    df["pred"] = pred[keep]
    df["decile"] = pd.qcut(-df["pred"].rank(method="first"), 10, labels=False) + 1
    for d, g in df.groupby("decile"):
        y_t = g.loc[g["arm"] == arm, outcome]
        y_c = g.loc[g["arm"] == "control", outcome]
        diff = y_t.mean() - y_c.mean()
        se = np.sqrt(y_t.var() / len(y_t) + y_c.var() / len(y_c))
        decile_rows.append({
            "comparison": f"{arm} vs control", "outcome": outcome, "learner": name,
            "decile": d, "n": len(g), "mean_predicted_uplift": g["pred"].mean(),
            "actual_uplift": diff, "ci_low": diff - 1.96 * se, "ci_high": diff + 1.96 * se,
        })

uplift_deciles = pd.DataFrame(decile_rows)

print(uplift_deciles[uplift_deciles["learner"] == "X-learner"].round(4))

# %% Part 4.1 - Targeting Rules (who gets which email)
## -----------------------------------------------------------------------------
## Part 4.1 - Targeting Rules (who gets which email)
## -----------------------------------------------------------------------------

#profit per customer = margin x spend - cost x (1 if emailed)
#a model-based rule emails a customer only when the predicted extra profit is
#positive: margin x predicted spend uplift - cost > 0, and picks the email with
#the higher predicted profit when both are positive.
n_test = len(test)


def best_email_rule(learner):
    """Per customer: 'none', 'mens' or 'womens', whichever has the highest
    predicted profit relative to no email (predicted spend uplift)."""
    gain_mens = margin * predictions[("mens", "spend", learner)] - cost
    gain_womens = margin * predictions[("womens", "spend", learner)] - cost
    choice = np.where(gain_mens >= gain_womens, "mens", "womens")
    return np.where(np.maximum(gain_mens, gain_womens) > 0, choice, "none")


def mens_if_profitable(learner):
    """Men's email only to customers with positive predicted extra profit."""
    gain = margin * predictions[("mens", "spend", learner)] - cost
    return np.where(gain > 0, "mens", "none")


rules = {
    "email no one": np.repeat("none", n_test),
    "everyone: mens email": np.repeat("mens", n_test),
    "everyone: womens email": np.repeat("womens", n_test),
    "mens email if profitable (T-learner)": mens_if_profitable("T-learner"),
    "mens email if profitable (X-learner)": mens_if_profitable("X-learner"),
    "best email per customer (T-learner)": best_email_rule("T-learner"),
    "best email per customer (X-learner)": best_email_rule("X-learner"),
}

for name, assign in rules.items():
    print(name, pd.Series(assign).value_counts(normalize=True).round(3).to_dict())

# %% Part 4.2 - Value of Each Rule (out-of-fold, with bootstrap CIs)
## -----------------------------------------------------------------------------
## Part 4.2 - Value of Each Rule (out-of-fold, with bootstrap CIs)
## -----------------------------------------------------------------------------

#how do we score a rule nobody actually ran? Because arms were randomized, the
#customers whose ACTUAL arm matches what the rule would assign are a fair
#sample of what would happen under the rule. For each assigned arm a:
#   value = sum over a of  share assigned a  x  mean outcome among those
#           assigned a who actually received a
#(a stratified version of inverse-probability weighting)
actual_arm = test["arm"].astype(str).to_numpy()
spend_test = test["spend"].to_numpy()
visit_test = test["visit"].to_numpy()


def rule_value(assign, y, emailed_cost=0.0, rows=None):
    """Estimated mean outcome per customer if the rule were applied."""
    if rows is None:
        rows = np.arange(len(y))
    a, act, yy = assign[rows], actual_arm[rows], y[rows]
    total = 0.0
    for arm in ["none", "mens", "womens"]:
        assigned = a == arm
        if not assigned.any():
            continue
        match = assigned & (act == ("control" if arm == "none" else arm))
        cost_here = 0.0 if arm == "none" else emailed_cost
        total += assigned.mean() * (yy[match].mean() - cost_here)
    return total


profit_y = margin * spend_test   #gross profit from spend, before email cost

rng = np.random.default_rng(seed)
n_boot = 1000
boot_rows = [rng.integers(0, n_test, n_test) for _ in range(n_boot)]

baseline_name = "everyone: mens email"
value_rows = []
for name, assign in rules.items():
    profit = rule_value(assign, profit_y, cost)
    visits = rule_value(assign, visit_test)
    #paired bootstrap: same resampled customers for this rule and the baseline
    boot = np.array([rule_value(assign, profit_y, cost, r) for r in boot_rows])
    boot_base = np.array([rule_value(rules[baseline_name], profit_y, cost, r)
                          for r in boot_rows])
    diff = boot - boot_base
    value_rows.append({
        "rule": name,
        "share_emailed": (assign != "none").mean(),
        "share_mens": (assign == "mens").mean(),
        "share_womens": (assign == "womens").mean(),
        "visit_rate": visits,
        "profit_per_customer": profit,
        "profit_ci_low": np.quantile(boot, 0.025),
        "profit_ci_high": np.quantile(boot, 0.975),
        "profit_per_1000": 1000 * profit,
        "vs_mens_to_all_per_1000": 1000 * (profit - rule_value(rules[baseline_name], profit_y, cost)),
        "vs_mens_ci_low_per_1000": 1000 * np.quantile(diff, 0.025),
        "vs_mens_ci_high_per_1000": 1000 * np.quantile(diff, 0.975),
    })

rule_values = pd.DataFrame(value_rows)

print(rule_values.round(4))

# %% Part 5 - Who Benefits Most (out-of-fold, X-learner)
## -----------------------------------------------------------------------------
## Part 5 - Who Benefits Most (out-of-fold, X-learner)
## -----------------------------------------------------------------------------

#average predicted uplift by customer group: a readable summary of what the
#model learned. (Descriptive only: groups were not chosen from these numbers.)
profile = test[["recency", "bought_mens", "bought_womens", "newbie", "area",
                "channel", "history_segment"]].copy()
profile["recency_band"] = pd.cut(profile["recency"], [0, 3, 6, 9, 12],
                                 labels=["1-3 mo", "4-6 mo", "7-9 mo", "10-12 mo"])
profile["purchase_type"] = np.select(
    [(profile["bought_mens"] == 1) & (profile["bought_womens"] == 1),
     profile["bought_mens"] == 1],
    ["both", "mens only"], default="womens only")

for arm in treat_arms:
    for outcome in model_outcomes:
        profile[f"{arm}_{outcome}"] = predictions[(arm, outcome, "X-learner")]

who_rows = []
for var in ["purchase_type", "recency_band", "history_segment", "newbie",
            "area", "channel"]:
    grouped = profile.groupby(var, observed=True)
    summary = grouped[[f"{a}_{o}" for a in treat_arms for o in model_outcomes]].mean()
    summary["n"] = grouped.size()
    summary = summary.reset_index().rename(columns={var: "level"})
    summary.insert(0, "variable", var)
    summary["level"] = summary["level"].astype(str)
    who_rows.append(summary)

who_benefits = pd.concat(who_rows, ignore_index=True)

print(who_benefits.round(4))

# %% Part 6 - Save Results
## -----------------------------------------------------------------------------
## Part 6 - Save Results
## -----------------------------------------------------------------------------

write_tab(fold_check, "fold_check", tables_file)
write_tab(pred_summary, "predicted_uplift", tables_file)
write_tab(qini_summary, "qini_summary", tables_file)
write_tab(qini_points, "qini_curve_points", tables_file)
write_tab(uplift_deciles, "uplift_by_decile", tables_file)
write_tab(rule_values, "targeting_rules", tables_file)
write_tab(who_benefits, "who_benefits", tables_file)

## -----------------------------------------------------------------------------
## END SCRIPT
## -----------------------------------------------------------------------------

# %%
