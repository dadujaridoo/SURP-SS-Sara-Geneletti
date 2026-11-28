"""
=====================================================================
  BIAS-BREAKING VARIABLE SIMULATION
  (a simplified version of Geneletti, Richardson & Best, 2009)
=====================================================================

THE STORY
---------
A town wants to know whether living near a busy road ("exposure", W)
causes a rare illness ("disease", Y).

They run a case-control study:
  * CASES    = people with the illness (found through the hospital)
  * CONTROLS = healthy people, invited at random by letter

THE PROBLEM
-----------
Healthy people on low incomes are less likely to reply to the letter.
Low-income people are also more likely to live near busy roads.
So the controls end up with too FEW exposed people, which makes the
road look more dangerous than it really is.  This is SELECTION BIAS.

THE FIX (the "bias-breaking variable", B)
-----------------------------------------
B = income group (High / Middle / Low).

Key assumption:  WITHIN each income group, whether a person replies
has nothing to do with whether they live near a road.
  -> So the % exposed inside each income group is still trustworthy.
  -> The only thing wrong is the MIX of income groups in the study.

If we know the true mix from outside data (a census), we can reweight:

    true % exposed = sum over groups of
                     (% exposed in that group, from the study)
                   x (share of that group, from the census)

This is equation (4.3) in the paper.

HOW TO USE THIS FILE
--------------------
1. Change the numbers in the INPUTS section below.
2. Run:  python bias_breaker_simulation.py
3. Compare the "naive" odds ratio with the "adjusted" one.

Needs: numpy (required), matplotlib (optional, for the plot).
=====================================================================
"""

import numpy as np
from random import randint

# =====================================================================
#                              INPUTS
# =====================================================================

# --- Where the "town" comes from --------------------------------------
DATA_SOURCE = "nhanes"
#   "simulated" -> build an artificial town from the inputs below.
#   "nhanes"    -> use real US survey data via nhanes_loader.py
#                  (B = income group, W = ever smoked, Y = COPD).
#                  The population, exposure and disease inputs below are
#                  then ignored, because the real data supplies them.
#                  Recommended with NHANES: N_CONTROLS_INVITED = 1_500
#                  and CENSUS_TYPE = "conditional" (COPD is not rare
#                  enough in over-40s for the marginal shortcut).

# --- The population -------------------------------------------------
# POPULATION_SIZE = 1_000_000   # number of people in the whole town

GROUP_NAMES = ["High income", "Middle income", "Low income"]   # the levels of B

GROUP_SHARES = [0.20, 0.60, 0.20]
# Fraction of the town in each income group. Must add up to 1.
# (These match the 20/60/20 split used in the paper's simulations.)

EXPOSURE_PROB_BY_GROUP = [0.05, 0.10, 0.30]
# Chance of living near a busy road, for each income group.
# Exposure is more common in the low-income group. This link between
# B and W is what lets selection on B distort the exposure figures.

# --- The disease ----------------------------------------------------
BASELINE_DISEASE_PROB = 0.005
# Chance of getting the illness if NOT exposed. Keep it small: the
# method (and case-control studies in general) suit rare diseases.

TRUE_EFFECT_OR = 2.0
# How much exposure multiplies the ODDS of disease. 1.0 = no effect.
# This is the answer the study is trying to find.

GROUP_EFFECT_ON_DISEASE = [1.0, 1.0, 1.0]
# Extra multiplier on the odds of disease for each income group.
# Leave as all 1.0 so income does not cause the disease directly
# (B is then NOT a confounder, which keeps the story simple).

# --- Who takes part in the study -------------------------------------
N_CONTROLS_INVITED = 500    # number of healthy people sent a letter

CASE_PARTICIPATION_BY_GROUP = [0.9, 0.9, 0.9]
# Chance a CASE agrees to take part, by income group.
# Cases are usually keen, so these are equal: no case selection bias.

CONTROL_PARTICIPATION_BY_GROUP = [0.5, 0.5, 0.5]
# Chance a CONTROL replies, by income group.  <-- THIS CREATES THE BIAS.
# Try [0.5, 0.5, 0.5] to see what happens with no selection bias.

EXPOSED_CONTROL_PARTICIPATION_MULTIPLIER = 1.0
# Multiplies the reply chance of EXPOSED controls on top of the above.
#   1.0  -> reply depends only on income: the bias-breaker assumption
#           holds and the correction should work.
#   0.5  -> exposed people reply less EVEN WITHIN an income group: the
#           assumption is broken and the correction will fail.

# --- The outside ("census") data --------------------------------------
CENSUS_SAMPLE_SIZE = 50_000
# Number of townspeople in the census sample used to estimate the
# true mix of income groups. Bigger = more accurate weights.

CENSUS_TYPE = "conditional"
# How the census weights are worked out:
#   "marginal"    -> share of each group among EVERYONE, p(B).
#                    Fine when the disease is rare (paper eq. 4.4).
#   "conditional" -> share of each group among healthy people only,
#                    p(B | Y=0). Needs to know who is ill (eq. 4.3).

# --- Simulation settings --------------------------------------------
N_REPEATS = 500   # how many times to re-run the study
RANDOM_SEED = randint(0, 1000)   # change for different random numbers; fixed = repeatable

# =====================================================================
#                     END OF INPUTS
# =====================================================================


rng = np.random.default_rng(RANDOM_SEED)
N_GROUPS = len(GROUP_NAMES)


def check_inputs():
    """Catch common typing mistakes before running."""
    lists = [GROUP_SHARES, EXPOSURE_PROB_BY_GROUP, GROUP_EFFECT_ON_DISEASE,
             CASE_PARTICIPATION_BY_GROUP, CONTROL_PARTICIPATION_BY_GROUP]
    for x in lists:
        assert len(x) == N_GROUPS, "Every per-group list needs one value per group."
    assert abs(sum(GROUP_SHARES) - 1) < 1e-9, "GROUP_SHARES must add up to 1."
    assert CENSUS_TYPE in ("marginal", "conditional")
    assert DATA_SOURCE in ("simulated", "nhanes")


def odds_ratio(p_exposed_cases, p_exposed_controls):
    """
    Odds ratio from the exposure probabilities in cases (pi_1) and
    controls (pi_0).  Paper equation (3.5):
        OR = pi_1 (1 - pi_0) / ((1 - pi_1) pi_0)
    """
    p1, p0 = p_exposed_cases, p_exposed_controls
    return (p1 * (1 - p0)) / ((1 - p1) * p0)


# ---------------------------------------------------------------------
# STEP 1: build the town
# ---------------------------------------------------------------------
def make_population():
    # Income group (B) for each person: 0, 1 or 2
    B = rng.choice(N_GROUPS, size=POPULATION_SIZE, p=GROUP_SHARES)

    # Exposure (W): depends on income group
    W = rng.random(POPULATION_SIZE) < np.array(EXPOSURE_PROB_BY_GROUP)[B]

    # Disease (Y): odds = baseline odds x OR (if exposed) x group effect
    base_odds = BASELINE_DISEASE_PROB / (1 - BASELINE_DISEASE_PROB)
    odds = base_odds * np.where(W, TRUE_EFFECT_OR, 1.0) \
                     * np.array(GROUP_EFFECT_ON_DISEASE)[B]
    Y = rng.random(POPULATION_SIZE) < odds / (1 + odds)

    return B, W, Y


# ---------------------------------------------------------------------
# STEP 2: run one case-control study on the town
# ---------------------------------------------------------------------
def run_study(B, W, Y):
    """Returns the income group and exposure of everyone who took part."""

    # Cases: every ill person is invited, some agree
    case_idx = np.flatnonzero(Y)
    agree = rng.random(case_idx.size) < np.array(CASE_PARTICIPATION_BY_GROUP)[B[case_idx]]
    cases = case_idx[agree]

    # Controls: a random set of healthy people is invited, some reply
    healthy_idx = np.flatnonzero(~Y)
    invited = rng.choice(healthy_idx, size=N_CONTROLS_INVITED, replace=False)
    p_reply = np.array(CONTROL_PARTICIPATION_BY_GROUP)[B[invited]]
    p_reply = p_reply * np.where(W[invited], EXPOSED_CONTROL_PARTICIPATION_MULTIPLIER, 1.0)
    controls = invited[rng.random(invited.size) < p_reply]

    return (B[cases], W[cases]), (B[controls], W[controls])


# ---------------------------------------------------------------------
# STEP 3: get the census weights, theta_i
# ---------------------------------------------------------------------
def census_weights(B, Y, disease_status):
    """
    Estimated share of each income group, from outside data.
    'disease_status' = 1 for cases, 0 for controls.
    """
    sample = rng.choice(POPULATION_SIZE, size=CENSUS_SAMPLE_SIZE, replace=False)
    B_s, Y_s = B[sample], Y[sample]

    if CENSUS_TYPE == "conditional":
        B_s = B_s[Y_s == disease_status]   # p(B | Y = y)
    # otherwise use everyone: p(B)          (marginal approximation)

    counts = np.bincount(B_s, minlength=N_GROUPS)
    return counts / counts.sum()


# ---------------------------------------------------------------------
# STEP 4: the two estimates of "% exposed"
# ---------------------------------------------------------------------
def naive_exposure(W_group):
    """Just the % exposed in the study sample (paper eq. 4.5)."""
    return W_group.mean()


def adjusted_exposure(B_group, W_group, theta):
    """
    Reweighted % exposed (paper eq. 4.6):
        sum over groups i of  (% exposed in group i, from study) x theta_i
    """
    total = 0.0
    for i in range(N_GROUPS):
        in_group = B_group == i
        if in_group.sum() == 0:
            continue  # nobody from this group took part; skip it
        pct_exposed_in_group = W_group[in_group].mean()
        total += pct_exposed_in_group * theta[i]
    return total


# ---------------------------------------------------------------------
# A WALK-THROUGH OF ONE STUDY, so you can see every number
# ---------------------------------------------------------------------
def show_one_study(B, W, Y):
    (Bc, Wc), (Bk, Wk) = run_study(B, W, Y)
    theta = census_weights(B, Y, disease_status=0)

    print("\n" + "=" * 70)
    print("ONE STUDY IN DETAIL (controls, where the bias is)")
    print("=" * 70)
    print(f"{'Group':<15}{'Share in':>10}{'Share in':>10}"
          f"{'% exposed':>12}{'% exposed':>12}")
    print(f"{'':<15}{'study':>10}{'census':>10}"
          f"{'in study':>12}{'in town':>12}")
    healthy = ~Y
    for i, name in enumerate(GROUP_NAMES):
        share_study = (Bk == i).mean()
        pct_study = Wk[Bk == i].mean() if (Bk == i).any() else float("nan")
        pct_town = W[healthy & (B == i)].mean()
        print(f"{name:<15}{share_study:>10.1%}{theta[i]:>10.1%}"
              f"{pct_study:>12.1%}{pct_town:>12.1%}")

    print("\nNotice:")
    print(" * 'Share in study' is wrong: low-income people are under-represented.")
    print(" * '% exposed in study' roughly matches '% exposed in town' in each group")
    print("   (provided EXPOSED_CONTROL_PARTICIPATION_MULTIPLIER = 1; small")
    print("   groups are noisy, so expect some wobble).")
    print(" * So we keep the within-group %s and swap in the census shares.")

    naive = naive_exposure(Wk)
    adjusted = adjusted_exposure(Bk, Wk, theta)
    truth = W[healthy].mean()
    print(f"\n% exposed among controls:  naive {naive:.1%}   "
          f"adjusted {adjusted:.1%}   true {truth:.1%}")


# ---------------------------------------------------------------------
# MAIN: repeat the study many times and compare
# ---------------------------------------------------------------------
def main():
    global POPULATION_SIZE, CENSUS_SAMPLE_SIZE, N_CONTROLS_INVITED
    check_inputs()

    if DATA_SOURCE == "nhanes":
        from nhanes_loader import load_nhanes
        print("Loading NHANES as the town...")
        B, W, Y = load_nhanes()
        POPULATION_SIZE = len(B)
        # A real survey is much smaller than the simulated town, so make
        # sure we don't ask for more people than exist.
        CENSUS_SAMPLE_SIZE = min(CENSUS_SAMPLE_SIZE, POPULATION_SIZE)
        N_CONTROLS_INVITED = min(N_CONTROLS_INVITED, int(0.5 * (~Y).sum()))
    else:
        print("Building the town...")
        B, W, Y = make_population()

    # The real answer, worked out from the whole town
    true_or = odds_ratio(W[Y].mean(), W[~Y].mean())
    print(f"Population: {POPULATION_SIZE:,} people, {Y.sum():,} ill "
          f"({Y.mean():.2%}).")
    print(f"TRUE odds ratio in the whole town: {true_or:.2f}")

    show_one_study(B, W, Y)

    print(f"\nRepeating the study {N_REPEATS} times...")
    naive_ors, adjusted_ors = [], []
    for _ in range(N_REPEATS):
        (Bc, Wc), (Bk, Wk) = run_study(B, W, Y)

        # Naive: use the study as it is
        naive_ors.append(odds_ratio(naive_exposure(Wc), naive_exposure(Wk)))

        # Adjusted: reweight the CONTROLS using the census shares.
        theta_controls = census_weights(B, Y, disease_status=0)
        p0 = adjusted_exposure(Bk, Wk, theta_controls)

        # Cases have no selection bias by default, so their naive % is
        # fine. (The marginal p(B) would be the wrong weights for cases
        # anyway, as ill people may have a different income mix.)
        # If you add case selection bias, use CENSUS_TYPE="conditional"
        # so the cases can be reweighted with p(B | Y=1).
        if CENSUS_TYPE == "conditional":
            p1 = adjusted_exposure(Bc, Wc, census_weights(B, Y, disease_status=1))
        else:
            p1 = naive_exposure(Wc)
        adjusted_ors.append(odds_ratio(p1, p0))

    naive_ors, adjusted_ors = np.array(naive_ors), np.array(adjusted_ors)

    print("\n" + "=" * 70)
    print("RESULTS OVER ALL REPEATS")
    print("=" * 70)
    print(f"{'Estimate':<12}{'Average OR':>12}{'Middle 90% of studies':>26}")
    for label, ors in [("Naive", naive_ors), ("Adjusted", adjusted_ors)]:
        lo, hi = np.percentile(ors, [5, 95])
        print(f"{label:<12}{ors.mean():>12.2f}{f'{lo:.2f} to {hi:.2f}':>26}")
    print(f"{'Truth':<12}{true_or:>12.2f}")

    # The "bias check" from Section 6 of the paper
    gap = abs(np.log(naive_ors.mean()) - np.log(adjusted_ors.mean()))
    print("\nBias check: ", end="")
    if gap > 0.05:
        print("naive and adjusted differ -> evidence of selection bias "
              "acting through income.")
    else:
        print("naive and adjusted agree -> no sign of selection bias "
              "acting through income.")

    make_plot(naive_ors, adjusted_ors, true_or)


def make_plot(naive_ors, adjusted_ors, true_or):
    """Histogram of naive vs adjusted odds ratios over all repeats.
    Same style for both data sources; titles and file name change."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed, skipping the plot)")
        return

    if DATA_SOURCE == "nhanes":
        title = "NHANES 2021-23: correcting selection bias with income as bias breaker"
        subtitle = (f"Exposure = ever smoked, disease = COPD, adults {get_min_age()}+, "
                    f"{N_REPEATS} simulated case-control studies")
        filename = "nhanes_bias_breaker_results.png"
    else:
        title = "Correcting selection bias with a bias-breaking variable"
        subtitle = f"Simulated town, {N_REPEATS} simulated case-control studies"
        filename = "bias_breaker_results.png"

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.linspace(min(naive_ors.min(), adjusted_ors.min()),
                       max(naive_ors.max(), adjusted_ors.max()), 40)
    ax.hist(naive_ors, bins=bins, alpha=0.6, label="Naive")
    ax.hist(adjusted_ors, bins=bins, alpha=0.6, label="Adjusted (bias breaker)")
    ax.axvline(true_or, color="black", linestyle="--", label=f"Truth ({true_or:.2f})")
    ax.set_xlabel("Estimated odds ratio")
    ax.set_ylabel(f"Number of simulated studies (out of {N_REPEATS})")
    ax.set_title(title, fontsize=11)
    fig.text(0.5, 0.005, subtitle, ha="center", fontsize=8, color="0.35")
    ax.legend()
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(filename, dpi=150)
    print(f"\nPlot saved as {filename}")


def get_min_age():
    try:
        from nhanes_loader import MIN_AGE
        return MIN_AGE
    except ImportError:
        return "?"


if __name__ == "__main__":
    main()