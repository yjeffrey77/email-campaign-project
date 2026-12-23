"""Helpers for saving tables to the project's Excel workbooks.

Each script writes its own workbook in outputs/tables, named after the script
(e.g. 03-check-experiment.py -> 03-check-experiment.xlsx), one tab per table.
"""

import pandas as pd

from hillstrom.paths import TABLES_DIR


def start_workbook(workbook):
    """Delete last run's copy of a workbook so each run rebuilds it from scratch
    (no stale tabs left over). Returns the workbook name for write_tab()."""
    (TABLES_DIR / workbook).unlink(missing_ok=True)
    return workbook


def write_tab(df, sheet_name, workbook, index=False):
    """Write a data frame to one tab of a workbook in outputs/tables.

    Creates the workbook if it doesn't exist. If the tab already exists it is
    replaced. Excel tab names can be at most 31 characters.
    """
    path = TABLES_DIR / workbook
    if path.exists():
        with pd.ExcelWriter(path, mode="a", engine="openpyxl",
                            if_sheet_exists="replace") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=index)
    else:
        with pd.ExcelWriter(path, mode="w", engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=index)
