"""
=====================================================================
  RECREATING SECTION 5.1 / FIGURE 2 OF GENELETTI, RICHARDSON & BEST
=====================================================================

WHAT FIGURE 2 SHOWS
-------------------
For a series of increasingly biased case-control studies, how far each
estimate of the odds ratio is from the truth, on the log scale:

    y-axis = log(estimated OR) - log(true OR)      (0 = perfect)
    x-axis = chance that a healthy LOW-income person takes part
             (smaller = stronger selection bias, so bias grows to the right)

Two panels, like the paper:
  (a) Study 1: extra data come from INSIDE the study
      ("partial participants": people who refused the questionnaire
       but whose income group is still known)          -> theta^c, theta^m
  (b) Study 2: extra data come from OUTSIDE the study
      (a disease registry or a census)                 -> theta^c*, theta^m*

Five lines in each panel (same names as the paper's key):
  naive       odds ratio from the plain 2 x 2 table of the biased study
  naive cond  logistic regression of disease on exposure + income group,
              fitted to the biased study (the usual epidemiology fix)
  conditional bias-breaker estimate using p(B | healthy)
  marginal    bias-breaker estimate using p(B) for everyone
  benchmark   logistic regression fitted to an UNBIASED study (for reference)

THE "TOWN"
----------
DATA_SOURCE = "nhanes_like" builds an artificial population whose
numbers are chosen to look like NHANES (B = income group, W = ever
smoked, Y = a lung disease). These are illustrative values, NOT
taken from NHANES.

DATA_SOURCE = "nhanes" uses the real NHANES data via nhanes_loader.py.
The real data fix the true odds ratio, so both panels share it.

Needs: numpy, matplotlib  (pandas too, for the real NHANES option)
Run:   python figure2_recreation.py
=====================================================================
"""

import numpy as np
import random
# =====================================================================
#                              INPUTS
# =====================================================================

DATA_SOURCE = "nhanes_like"     # "nhanes_like" or "nhanes"
RANDOM_SEED = random.randint(0,10000)

# --- The NHANES-like artificial population (ignored for real NHANES) --
POPULATION_SIZE = 1_000_000
GROUP_NAMES = ["High income", "Middle income", "Low income"]
GROUP_SHARES = [0.40, 0.30, 0.30]          # must add to 1
EXPOSURE_PROB_BY_GROUP = [0.30, 0.34, 0.60]
# Chance of having ever smoked in each income group. Smoking is much
# more common in the low-income group, which is the B -> W link that
# selection exploits. (The paper's simulations likewise put the highest
# exposure in the most deprived group.)

BASELINE_DISEASE_PROB = 0.01
# Chance of the disease among non-smokers in the high-income group.
# Kept small: case-control methods (and the marginal shortcut) suit
# rare diseases.

# One scenario per panel, like the paper:
#   panel (a): OR = 2, income does not cause disease (no confounding)
#   panel (b): OR = 2.41, income ALSO affects disease (confounding)
PANEL_SCENARIOS = {
    "a": {"effect_or": 2.00, "income_effect_on_disease": [1.0, 1.0, 1.0]},
    "b": {"effect_or": 2.41, "income_effect_on_disease": [1.0, 1.3, 1.8]},
}
# "income_effect_on_disease" multiplies the odds of disease in each
# income group. Values other than 1 make income a confounder.

# --- The case-control study ------------------------------------------
N_CASES = 1_000              # cases sampled (all take part: no case bias)
N_CONTROLS_INVITED = 3_000   # healthy people invited

CONTROL_REPLY_HIGH = 0.80    # chance a healthy high-income person replies
CONTROL_REPLY_MIDDLE = 0.60  # chance a healthy middle-income person replies
LOW_INCOME_REPLY_VALUES = [0.5, 0.4, 0.3, 0.2, 0.1]
# The x-axis: chance a healthy LOW-income person replies. Each value
# is one point on every line. Smaller = more selection bias.

PARTIAL_INFO_PROB = 1.0
# Study 1 only: of the invited controls who do NOT take part, the
# fraction whose income group is still known ("partial participants").
# 1.0 = all of them, as when income comes from the address.

# --- Outside data (Study 2) ------------------------------------------
EXTERNAL_SAMPLE_SIZE = 20_000
# Size of the census (everyone) and of the registry (healthy people)
# samples used to estimate theta^m* and theta^c*.

LOGISTIC_INCOME_TERM = "linear"
# How income enters the "naive cond" and "benchmark" logistic regressions:
#   "linear"     -> one number, 0/1/2, as in the paper's eq. 5.1
#                   (beta_w * w + beta_b * b). Simple, but it forces the
#                   income effect to be a straight line.
#   "categories" -> a separate term for each income group. More flexible;
#                   try it to see how much of naive cond's error was
#                   due to the straight-line assumption.

N_REPEATS = 300   # studies simulated per point (the paper used 1000)

OUTPUT_FILE = "figure2_recreation.png"

# =====================================================================
#                          END OF INPUTS
# =====================================================================

rng = np.random.default_rng(RANDOM_SEED)
N_GROUPS = 3


# ---------------------------------------------------------------------
# Basic building blocks
# ---------------------------------------------------------------------
def odds_ratio(p1, p0):
    """OR from exposure probability in cases (p1) and controls (p0); eq. 3.5."""
    return (p1 * (1 - p0)) / ((1 - p1) * p0)


def make_population(effect_or, income_effect):
    B = rng.choice(N_GROUPS, size=POPULATION_SIZE, p=GROUP_SHARES)
    W = rng.random(POPULATION_SIZE) < np.array(EXPOSURE_PROB_BY_GROUP)[B]
    base_odds = BASELINE_DISEASE_PROB / (1 - BASELINE_DISEASE_PROB)
    odds = base_odds * np.where(W, effect_or, 1.0) * np.array(income_effect)[B]
    Y = rng.random(POPULATION_SIZE) < odds / (1 + odds)
    return B, W, Y


def logistic_or(W, B, Y, n_iter=25):
    """
    Logistic regression of disease on exposure and income (paper eq. 5.1):
        linear:      logit p(Y=1) = b0 + bw*W + bb*B
        categories:  logit p(Y=1) = b0 + bw*W + b1*[B=1] + b2*[B=2]
    Fitted by Newton-Raphson. Returns exp(bw), the odds ratio for
    exposure holding income fixed. Written by hand so only numpy is needed.
    """
    if LOGISTIC_INCOME_TERM == "linear":
        X = np.column_stack([np.ones(len(W)), W, B]).astype(float)
    else:
        X = np.column_stack([np.ones(len(W)), W, B == 1, B == 2]).astype(float)
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-X @ beta))
        grad = X.T @ (Y - p)
        hess = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return np.exp(beta[1])


def group_shares(B_values):
    counts = np.bincount(B_values, minlength=N_GROUPS)
    return counts / counts.sum()


def adjusted_exposure(B_group, W_group, theta):
    """Post-stratified exposure probability (paper eq. 4.6):
       sum_i  (% exposed in group i, from study) x theta_i"""
    total = 0.0
    for i in range(N_GROUPS):
        g = B_group == i
        if g.any():
            total += W_group[g].mean() * theta[i]
    return total


# ---------------------------------------------------------------------
# One simulated study and all five estimators
# ---------------------------------------------------------------------
def one_study(B, W, Y, low_reply, census_B, registry_B):
    cases_all = np.flatnonzero(Y)
    healthy_all = np.flatnonzero(~Y)

    cases = rng.choice(cases_all, size=min(N_CASES, cases_all.size), replace=False)
    invited = rng.choice(healthy_all, size=N_CONTROLS_INVITED, replace=False)

    # Biased reply: depends only on income group (bias-breaker assumption)
    reply_prob = np.array([CONTROL_REPLY_HIGH, CONTROL_REPLY_MIDDLE, low_reply])[B[invited]]
    replied = rng.random(invited.size) < reply_prob
    controls = invited[replied]
    partial = invited[~replied & (rng.random(invited.size) < PARTIAL_INFO_PROB)]

    Bc, Wc = B[cases], W[cases]
    Bk, Wk = B[controls], W[controls]
    p1 = Wc.mean()   # no case selection bias, so the naive case figure is fine

    # Biased study as one data set, for logistic regression
    B_st = np.concatenate([Bc, Bk])
    W_st = np.concatenate([Wc, Wk])
    Y_st = np.concatenate([np.ones(Bc.size), np.zeros(Bk.size)])

    # Unbiased benchmark study: same invitations, but everyone replies
    B_bm = np.concatenate([Bc, B[invited]])
    W_bm = np.concatenate([Wc, W[invited]])
    Y_bm = np.concatenate([np.ones(Bc.size), np.zeros(invited.size)])

    # --- weights theta for each estimator (paper Table 1) ---
    theta_c = group_shares(np.concatenate([Bk, B[partial]]))          # eq 4.7
    theta_m = group_shares(np.concatenate([Bc, Bk, B[partial]]))      # eq 4.9
    theta_c_star = group_shares(registry_B)                            # eq 4.8
    theta_m_star = group_shares(census_B)                              # eq 4.10

    return {
        "naive": odds_ratio(p1, Wk.mean()),
        "naive cond": logistic_or(W_st, B_st, Y_st),
        "conditional (internal)": odds_ratio(p1, adjusted_exposure(Bk, Wk, theta_c)),
        "marginal (internal)": odds_ratio(p1, adjusted_exposure(Bk, Wk, theta_m)),
        "conditional (external)": odds_ratio(p1, adjusted_exposure(Bk, Wk, theta_c_star)),
        "marginal (external)": odds_ratio(p1, adjusted_exposure(Bk, Wk, theta_m_star)),
        "benchmark": logistic_or(W_bm, B_bm, Y_bm),
    }


# ---------------------------------------------------------------------
# Run one panel's scenario across all x-axis values
# ---------------------------------------------------------------------
def run_scenario(B, W, Y):
    true_or = odds_ratio(W[Y].mean(), W[~Y].mean())   # crude population OR, eq 3.5

    # Outside data: drawn once, like a real census or registry
    n_ext = min(EXTERNAL_SAMPLE_SIZE, B.size)
    census_B = B[rng.choice(B.size, size=n_ext, replace=False)]
    healthy = np.flatnonzero(~Y)
    registry_B = B[rng.choice(healthy, size=min(n_ext, healthy.size), replace=False)]

    results = {}   # estimator -> list of mean log-bias, one per x value
    extreme = {}   # estimator -> all ORs at the most biased x value
    for low_reply in LOW_INCOME_REPLY_VALUES:
        runs = [one_study(B, W, Y, low_reply, census_B, registry_B)
                for _ in range(N_REPEATS)]
        for name in runs[0]:
            ors = np.array([r[name] for r in runs])
            results.setdefault(name, []).append(np.mean(np.log(ors)) - np.log(true_or))
            if low_reply == LOW_INCOME_REPLY_VALUES[-1]:
                extreme[name] = ors
    return true_or, results, extreme


# ---------------------------------------------------------------------
# Plot in the style of Figure 2
# ---------------------------------------------------------------------
STYLES = {   # estimator: (label, marker, linestyle)
    "naive": ("naive", "o", "-"),
    "naive cond": ("naive cond", "^", "--"),
    "conditional": ("conditional", "x", "-."),
    "marginal": ("marginal", "D", "--"),
    "benchmark": ("benchmark", "+", ":"),
}


def plot(panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    x = np.arange(len(LOW_INCOME_REPLY_VALUES))

    for ax, (key, study, source) in zip(axes, [("a", 1, "internal"), ("b", 2, "external")]):
        true_or, res = panels[key]
        for short, (label, marker, ls) in STYLES.items():
            name = f"{short} ({source})" if short in ("conditional", "marginal") else short
            ax.plot(x, res[name], marker=marker, linestyle=ls, color="black",
                    markerfacecolor="none", markersize=7, label=label)
        ax.axhline(0, color="0.7", linewidth=0.8)
        ax.set_xticks(x, [str(v) for v in LOW_INCOME_REPLY_VALUES])
        ax.set_xlabel("p(reply | low income, healthy),  selection bias increases →")
        ax.set_title(f"({key}) Sim Study {study}, true OR = {true_or:.2f}", fontsize=11)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("log(estimated OR) − log(true OR)")

    src = ("Real NHANES 2021–23 (ever smoked vs COPD, by income)"
           if DATA_SOURCE == "nhanes"
           else "NHANES-like artificial population (illustrative values)")
    fig.suptitle(f"Recreation of Figure 2, Geneletti et al. (2009) — {src}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=150)
    print(f"\nPlot saved as {OUTPUT_FILE}")


def print_table(panels_extreme):
    """Like the paper's Table 2: the most biased setting."""
    print("\n" + "=" * 72)
    print(f"MOST BIASED SETTING (low-income reply = {LOW_INCOME_REPLY_VALUES[-1]})")
    print("Range = middle 95% of simulated studies (not a confidence interval)")
    print("=" * 72)
    for key, study, source in [("a", 1, "internal"), ("b", 2, "external")]:
        true_or, ext = panels_extreme[key]
        print(f"\nSim Study {study}  (true OR = {true_or:.2f})")
        for name, ors in ext.items():
            if ("internal" in name and source != "internal") or \
               ("external" in name and source != "external"):
                continue
            lo, hi = np.percentile(ors, [2.5, 97.5])
            print(f"  {name:<24} mean OR {np.exp(np.log(ors).mean()):5.2f}"
                  f"   range {lo:5.2f} to {hi:5.2f}")


def main():
    panels, panels_extreme = {}, {}
    if DATA_SOURCE == "nhanes":
        global N_CASES, N_CONTROLS_INVITED
        from nhanes_loader import load_nhanes
        B, W, Y = load_nhanes()
        # A survey is small: keep requests within what exists
        N_CASES = min(N_CASES, int(Y.sum()))
        N_CONTROLS_INVITED = min(N_CONTROLS_INVITED, int(0.5 * (~Y).sum()))
        print("Note: real NHANES fixes the true OR, so both panels share it.")
        for key in ("a", "b"):
            print(f"Running panel ({key})...")
            true_or, res, ext = run_scenario(B, W, Y)
            panels[key], panels_extreme[key] = (true_or, res), (true_or, ext)
    else:
        for key, sc in PANEL_SCENARIOS.items():
            print(f"Building population for panel ({key})...")
            B, W, Y = make_population(sc["effect_or"], sc["income_effect_on_disease"])
            print(f"  {Y.mean():.1%} have the disease. Running studies...")
            true_or, res, ext = run_scenario(B, W, Y)
            panels[key], panels_extreme[key] = (true_or, res), (true_or, ext)

    print_table(panels_extreme)
    plot(panels)


if __name__ == "__main__":
    main()