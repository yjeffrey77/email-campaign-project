# Email campaign experiment and uplift targeting

**Question:** a retailer emailed customers at random. Should it send the campaign to everyone, only to the customers it actually moves, or not at all?

**Decision: ship the men's email to all customers.** See the one-page [decision memo](report/memo.qmd) and the [technical report](report/report.qmd).

- The men's email raised visits by 7.7 points (from a 10.6% baseline) and spend by $0.77 per customer. That is about $259 in profit per 1,000 customers emailed, and it stays profitable under every cost and margin assumption tested.
- Uplift models found almost no variation in who the men's email moves. The best targeted rule added +$8 per 1,000, and its confidence interval crosses zero.
- The women's email is the one worth targeting. It barely moves customers who have only bought men's items, so if it is sent at all, it should go to women's-item buyers, after a confirmatory test.

![Profit per 1,000 customers by targeting rule](outputs/figures/memo/fig2-profit-by-rule.png)

## Data

The public Kevin Hillstrom MineThatData E-Mail Analytics challenge (2008). About 64,000 customers were split at random into a men's email, a women's email and no email. The data records visits, conversions and spend over the following two weeks. Download it from Kaggle and save the CSV (`Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`) in `data/raw/`. The data is not stored in this repo.

## Methods

1. **Experiment checks:** sample ratio mismatch, covariate balance (standardized differences and a joint test), power and minimum detectable effect
2. **Average lift:** Welch confidence intervals, Holm correction, covariate-adjusted and bootstrap checks, and statistical versus practical (break-even) significance
3. **Uplift models:** T-learner and X-learner with gradient-boosted trees, 5-fold cross-fitting, Qini curves
4. **Targeting rules:** expected profit of each rule with paired bootstrap CIs, under the cost and margin assumptions in `config.yaml`

## Repo layout

```
config.yaml        seed, folds, alpha/power, cost and margin assumptions (with sources)
scripts/           run in order, 01 to 06
src/hillstrom/     shared helpers (paths, config, Excel tables, plot theme)
data/              raw and processed data (gitignored; processed is re-created by 01)
outputs/tables/    one workbook per script (e.g. 03-check-experiment.xlsx), one tab per table
outputs/figures/   EDA, check and uplift figures; memo/ holds the final figures from 06
report/            memo.qmd (one-page decision) and report.qmd (technical appendix)
```

## How to run

Requires [uv](https://docs.astral.sh/uv/) and [Quarto](https://quarto.org/).

```
uv sync
uv run python scripts/01-clean-data.py
uv run python scripts/02-explore-data.py
uv run python scripts/03-check-experiment.py
uv run python scripts/04-estimate-lift.py
uv run python scripts/05-fit-uplift-models.py    # about 1-2 minutes
uv run python scripts/06-make-figures.py
uv run quarto render report/memo.qmd
uv run quarto render report/report.qmd
```

The memo and report read every number from the workbooks in `outputs/tables/`. Re-running the scripts with new settings in `config.yaml` updates them automatically.
