################################################################################
##
## [ PROJ ] < Hillstrom Email Experiment and Uplift Targeting >
## [ FILE ] < 01-clean-data.py >
## [ AUTH ] < Jeffrey Yo >
## [ INIT ] < 12/21/26 >
##
################################################################################

#Goal: Loads the raw Hillstrom data, cleans it, and saves an analysis-ready file.

################################################################################

# %% libraries
## ---------------------------
## libraries
## ---------------------------
import pandas as pd

# %% directory paths
## ---------------------------
## directory paths
## ---------------------------
from hillstrom.paths import RAW_DIR, PROCESSED_DIR
from hillstrom.tables import start_workbook, write_tab

#tables from this script go to one workbook, one tab each (rebuilt every run)
tables_file = start_workbook("01-clean-data.xlsx")

# %% helper functions
## ---------------------------
## helper functions
## ---------------------------

#write_tab(df, sheet_name, tables_file) saves a table to a tab in
#outputs/tables/01-clean-data.xlsx
#(defined in src/hillstrom/tables.py)

# %% load & inspect data
## ---------------------------
## load & inspect data
## ---------------------------

#raw file downloaded manually from Kaggle into data/raw
#(Kevin Hillstrom MineThatData E-Mail Analytics challenge, 2008)
hillstrom_raw = pd.read_csv(
    RAW_DIR / "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)

#check
print(hillstrom_raw.shape)
print(hillstrom_raw.head())
print(hillstrom_raw.dtypes)

# %% Part 1.1 - Rename Columns
## -----------------------------------------------------------------------------
## Part 1.1 - Rename Columns
## -----------------------------------------------------------------------------

#mens/womens are PAST purchases (bought men's/women's merchandise in the past
#year), not the treatment. zip_code is an urban/suburban/rural label, not a zip.
hillstrom_c = hillstrom_raw.rename(columns={
    "mens": "bought_mens",
    "womens": "bought_womens",
    "zip_code": "area",
})

#check
print(hillstrom_c.columns.tolist())

# %% Part 1.2 - Recode Treatment
## -----------------------------------------------------------------------------
## Part 1.2 - Recode Treatment
## -----------------------------------------------------------------------------

#segment is the randomized arm; "No E-Mail" is the control
hillstrom_c["arm"] = pd.Categorical(
    hillstrom_c["segment"].map({
        "No E-Mail": "control",
        "Mens E-Mail": "mens",
        "Womens E-Mail": "womens",
    }),
    categories=["control", "mens", "womens"],
)

#0/1 flags: uplift models need one binary treatment per comparison
hillstrom_c["treat_any"] = (hillstrom_c["arm"] != "control").astype(int)
hillstrom_c["treat_mens"] = (hillstrom_c["arm"] == "mens").astype(int)
hillstrom_c["treat_womens"] = (hillstrom_c["arm"] == "womens").astype(int)

#check: every segment maps to one arm, flags line up
print(pd.crosstab(hillstrom_c["segment"], hillstrom_c["arm"]))
print(hillstrom_c.groupby("arm", observed=True)[
    ["treat_any", "treat_mens", "treat_womens"]].mean())

#drop the original column now that arm replaces it
hillstrom_c = hillstrom_c.drop(columns=["segment"])

# %% Part 1.3 - Recode Customer Features
## -----------------------------------------------------------------------------
## Part 1.3 - Recode Customer Features
## -----------------------------------------------------------------------------

#area: fix the source's "Surburban" typo, store as a category
hillstrom_c["area"] = pd.Categorical(
    hillstrom_c["area"].replace({"Surburban": "Suburban"}),
    categories=["Urban", "Suburban", "Rural"],
)

#history_segment: strip the "1) " prefix, make an ordered category
#(like an ordered factor in R). Keep numeric history for the models.
history_levels = ["$0 - $100", "$100 - $200", "$200 - $350", "$350 - $500",
                  "$500 - $750", "$750 - $1,000", "$1,000 +"]

hillstrom_c["history_segment"] = pd.Categorical(
    hillstrom_c["history_segment"].str.replace(r"^\d\) ", "", regex=True),
    categories=history_levels,
    ordered=True,
)

#channel: store as a category
hillstrom_c["channel"] = pd.Categorical(
    hillstrom_c["channel"],
    categories=["Phone", "Web", "Multichannel"],
)

#check: no values fell out of the categories (would show up as missing)
print(hillstrom_c["area"].value_counts(dropna=False))
print(hillstrom_c["history_segment"].value_counts(dropna=False, sort=False))
print(hillstrom_c["channel"].value_counts(dropna=False))

#reorder columns: treatment, customer features, outcomes
hillstrom_c = hillstrom_c[[
    "arm", "treat_any", "treat_mens", "treat_womens",
    "recency", "history", "history_segment", "bought_mens", "bought_womens",
    "area", "newbie", "channel",
    "visit", "conversion", "spend",
]]

print(hillstrom_c.head())

# %% Part 1.4 - Validation Checks
## -----------------------------------------------------------------------------
## Part 1.4 - Validation Checks
## -----------------------------------------------------------------------------

#note: ~6,500 rows look like duplicates, but there is no customer ID, so they
#are different customers with identical values. Do NOT drop them.
n_dup = hillstrom_c.duplicated().sum()

cleaning_checks = pd.DataFrame([
    {"check": "rows = 64,000",
     "value": len(hillstrom_c),
     "pass": len(hillstrom_c) == 64000},
    {"check": "no missing values",
     "value": int(hillstrom_c.isna().sum().sum()),
     "pass": hillstrom_c.isna().sum().sum() == 0},
    {"check": "conversion = 1 exactly when spend > 0",
     "value": int((hillstrom_c["conversion"] != (hillstrom_c["spend"] > 0)).sum()),
     "pass": (hillstrom_c["conversion"] == (hillstrom_c["spend"] > 0)).all()},
    {"check": "every converter visited",
     "value": int(((hillstrom_c["conversion"] == 1) & (hillstrom_c["visit"] == 0)).sum()),
     "pass": ((hillstrom_c["conversion"] == 0) | (hillstrom_c["visit"] == 1)).all()},
    {"check": "recency between 1 and 12 months",
     "value": f'{hillstrom_c["recency"].min()} to {hillstrom_c["recency"].max()}',
     "pass": hillstrom_c["recency"].between(1, 12).all()},
    {"check": "history > 0",
     "value": f'{hillstrom_c["history"].min():.2f} to {hillstrom_c["history"].max():.2f}',
     "pass": (hillstrom_c["history"] > 0).all()},
    {"check": "identical rows kept (no customer ID)",
     "value": int(n_dup),
     "pass": True},
])

print(cleaning_checks)

#arm counts (the sample ratio test itself is in 03-check-experiment)
arm_counts = (hillstrom_c["arm"].value_counts(sort=False)
              .rename_axis("arm").reset_index(name="n"))
arm_counts["share"] = arm_counts["n"] / arm_counts["n"].sum()

print(arm_counts)

#stop the script if any check fails
assert cleaning_checks["pass"].all(), "A cleaning check failed; see table above"

# %% Part 2 - Save Data
## -----------------------------------------------------------------------------
## Part 2 - Save Data
## -----------------------------------------------------------------------------

#parquet keeps the category types (like .rds in R); CSV would lose them
hillstrom_c.to_parquet(PROCESSED_DIR / "hillstrom_clean.parquet", index=False)

#checks to 01-clean-data.xlsx
write_tab(cleaning_checks, "cleaning_checks", tables_file)
write_tab(arm_counts, "arm_counts", tables_file)

## -----------------------------------------------------------------------------
## END SCRIPT
## -----------------------------------------------------------------------------
