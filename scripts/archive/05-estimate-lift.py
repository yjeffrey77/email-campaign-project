################################################################################
##
## [ PROJ ] < Hillstrom Email Experiment and Uplift Targeting >
## [ FILE ] < 05-estimate-lift.py >
## [ AUTH ] < Jeffrey Yo >
## [ INIT ] < 12/21/26 >
##
################################################################################

#Goal: Estimates average lift for each email versus control with confidence intervals, and compares statistical to practical significance.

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
from hillstrom.paths import RAW_DIR, PROCESSED_DIR, TABLES_DIR, FIGURES_DIR

# %% helper functions
## ---------------------------
## helper functions
## ---------------------------

# %% load & inspect data
## ---------------------------
## load & inspect data
## ---------------------------

# %% Part 1 - Lift by Arm and Outcome
## -----------------------------------------------------------------------------
## Part 1 - Lift by Arm and Outcome
## -----------------------------------------------------------------------------

# %% Part 2 - Confidence Intervals
## -----------------------------------------------------------------------------
## Part 2 - Confidence Intervals
## -----------------------------------------------------------------------------

# %% Part 3 - Practical Significance (cost and margin from config.yaml)
## -----------------------------------------------------------------------------
## Part 3 - Practical Significance (cost and margin from config.yaml)
## -----------------------------------------------------------------------------

# %% Part 4 - Save Results
## -----------------------------------------------------------------------------
## Part 4 - Save Results
## -----------------------------------------------------------------------------

## -----------------------------------------------------------------------------
## END SCRIPT
## -----------------------------------------------------------------------------
