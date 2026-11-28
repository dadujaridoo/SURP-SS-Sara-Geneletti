"""
=====================================================================
  NHANES LOADER for bias_breaker_simulation.py
=====================================================================

Turns real NHANES survey data (USA, August 2021 - August 2023) into
the three arrays the simulation needs, one entry per person:

    B = income group   (0 = High, 1 = Middle, 2 = Low)   <- bias breaker
    W = ever smoked    (True / False)                    <- exposure
    Y = has COPD       (True / False)                    <- disease

The NHANES sample then plays the role of "the town". The simulation
creates a biased case-control study from it, and the "true" odds
ratio is the one in the full NHANES sample.

FILES USED (all free, no login needed)
--------------------------------------
  DEMO_L.xpt  Demographics        -> RIDAGEYR (age), INDFMPIR (income ratio)
  SMQ_L.xpt   Smoking             -> SMQ020 (smoked 100+ cigarettes ever?)
  MCQ_L.xpt   Medical conditions  -> MCQ160P (ever told you had COPD,
                                      emphysema or chronic bronchitis?)

The script downloads them automatically on first run and saves them
next to this file. If the download fails, download them by hand from
the links in the README message and put them in the same folder.

Needs: pandas, numpy
=====================================================================
"""

import pandas as pd
import numpy as np
import os
import urllib.request

# =====================================================================
#                              INPUTS
# =====================================================================

BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/"
FILES = ["DEMO_L.xpt", "SMQ_L.xpt", "MCQ_L.xpt"]

DATA_FOLDER = os.path.dirname(os.path.abspath(__file__))
# Where the .xpt files are saved / looked for. Default: this file's folder.

MIN_AGE = 40
# Only keep people at least this old. COPD is rare in young adults,
# so including them adds lots of people who tell us little.

# Income groups from the family income-to-poverty ratio (INDFMPIR).
# A ratio of 1 means income exactly at the poverty line.
LOW_INCOME_BELOW = 2.0     # ratio < 2.0          -> Low income    (B = 2)
HIGH_INCOME_FROM = 4.0     # ratio >= 4.0         -> High income   (B = 0)
                           # everything in between -> Middle income (B = 1)

# Column names. Check these against the NHANES documentation pages
# if you switch to a different survey cycle; names sometimes change.
COL_ID = "SEQN"            # respondent ID, used to join the files
COL_AGE = "RIDAGEYR"
COL_INCOME = "INDFMPIR"
COL_SMOKED = "SMQ020"      # 1 = Yes, 2 = No, 7 = Refused, 9 = Don't know
COL_COPD = "MCQ160P"       # 1 = Yes, 2 = No, 7 = Refused, 9 = Don't know

# =====================================================================
#                         END OF INPUTS
# =====================================================================


def download_if_missing():
    """Fetch each NHANES file once and keep a local copy."""
    for name in FILES:
        path = os.path.join(DATA_FOLDER, name)
        if os.path.exists(path):
            continue
        url = BASE_URL + name
        print(f"Downloading {url} ...")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as err:
            raise RuntimeError(
                f"Could not download {name} ({err}).\n"
                f"Download it by hand from {url}\n"
                f"and save it in: {DATA_FOLDER}"
            )


def read_xpt(name):
    """NHANES files are in SAS 'transport' (.xpt) format."""
    return pd.read_sas(os.path.join(DATA_FOLDER, name), format="xport")


def yes_no(series):
    """Turn NHANES 1/2 codes into True/False. Refused, don't know and
    missing all become NaN so they can be dropped."""
    return series.map({1: True, 2: False})


def income_group(ratio):
    """Income-to-poverty ratio -> 0 (High), 1 (Middle), 2 (Low)."""
    return np.select(
        [ratio >= HIGH_INCOME_FROM, ratio < LOW_INCOME_BELOW],
        [0, 2],
        default=1,
    )


def build_arrays(demo, smq, mcq, verbose=True):
    """Join the three tables and make the B, W, Y arrays."""
    df = (demo[[COL_ID, COL_AGE, COL_INCOME]]
          .merge(smq[[COL_ID, COL_SMOKED]], on=COL_ID, how="inner") #Only keep people who appear in all three files
          .merge(mcq[[COL_ID, COL_COPD]], on=COL_ID, how="inner"))
    n_joined = len(df)
    print(f"Joined {n_joined:,} people from the three NHANES files.")

    df = df[df[COL_AGE] >= MIN_AGE].copy()
    df["W"] = yes_no(df[COL_SMOKED])
    df["Y"] = yes_no(df[COL_COPD])
    df = df.dropna(subset=[COL_INCOME, "W", "Y"])   # complete cases only
    df["B"] = income_group(df[COL_INCOME].to_numpy())
    print(df.head())

    B = df["B"].to_numpy(dtype=int)
    W = df["W"].to_numpy(dtype=bool)
    Y = df["Y"].to_numpy(dtype=bool)

    if verbose:
        print(f"NHANES: {n_joined:,} people in all three files; "
              f"{len(B):,} aged {MIN_AGE}+ with complete data.")
        names = ["High income", "Middle income", "Low income"]
        print(f"{'Group':<15}{'Share':>8}{'% smoked':>10}{'% COPD':>9}")
        for i, name in enumerate(names):
            g = B == i
            print(f"{name:<15}{g.mean():>8.1%}{W[g].mean():>10.1%}"
                  f"{Y[g].mean():>9.1%}")
        print(f"{'Everyone':<15}{1:>8.0%}{W.mean():>10.1%}{Y.mean():>9.1%}")
    return B, W, Y


def load_nhanes(verbose=True):
    """Main entry point: returns B, W, Y as numpy arrays."""
    download_if_missing()
    return build_arrays(read_xpt("DEMO_L.xpt"),
                        read_xpt("SMQ_L.xpt"),
                        read_xpt("MCQ_L.xpt"),
                        verbose=verbose)


if __name__ == "__main__":
    # Run this file on its own to check the data loads correctly.
    load_nhanes()