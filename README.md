# Email campaign experiment and uplift targeting

**Question:** a retailer emailed customers at random. Should it send the campaign to everyone, only to the customers it actually moves, or not at all?

**Decision:** _to come, see [report/memo.qmd](report/memo.qmd)._

## Data

The public Kevin Hillstrom MineThatData E-Mail Analytics challenge (2008): about 64,000 customers split at random into a men's email, a women's email and no email, with visits, conversions and spend over the following two weeks. `scripts/01-download-data.py` downloads it; the data is not stored in this repo.

## Methods

1. Experiment checks: sample ratio mismatch, covariate balance, power and minimum detectable effect
2. Average lift with confidence intervals, statistical versus practical significance
3. Uplift models (T-learner, X-learner) scored with Qini curves on held-out customers
4. Expected gain from each targeting rule, under the cost assumptions in `config.yaml`

## Repo layout

```
config.yaml        seed, test share, cost and margin assumptions
scripts/           run in order, 01 to 07
src/hillstrom/     shared helpers (folder paths)
data/              raw and processed data (gitignored, re-created by 01 and 02)
outputs/tables/    diagnostics.xlsx and uplift.xlsx, one tab per table
outputs/figures/   figures used in the memo and report
report/            memo.qmd (one-page decision) and report.qmd (technical appendix)
```

## How to run

Requires [uv](https://docs.astral.sh/uv/) and [Quarto](https://quarto.org/).

```
uv sync
make all
```

## How I used AI

_To fill in as the project goes: what I wrote myself, and what I handed to AI (for example plotting code, refactoring, README drafts)._
