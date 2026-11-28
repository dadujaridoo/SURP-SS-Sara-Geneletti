"""
=====================================================================
  SINGLE-STUDY VARIANCE FOR THE NHANES VERSION
  (bias_breaker_simulation.py with DATA_SOURCE = "nhanes")
=====================================================================

For any choice of control participation rates, this works out:
  * the bias of the naive log odds ratio
  * the standard deviation (SD) of the naive and adjusted log ORs
  * their correlation
  * the chance that ONE adjusted study is further from the truth
    than the naive one

first with formulas (delta method), then checked by simulation.

Put this file next to bias_breaker_simulation.py and nhanes_loader.py.
Needs: numpy, pandas.
=====================================================================
"""

import numpy as np

# =====================================================================
#                              INPUTS
# =====================================================================

PARTICIPATION_SETTINGS = [
    [0.80, 0.50, 0.2],   # default: strong selection bias
    [0.60, 0.50, 0.40],
    [0.50, 0.50, 0.50],   # equal reply rates: no selection bias
]
# Each row = CONTROL_PARTICIPATION_BY_GROUP for (High, Middle, Low).
# Add or change rows to get the values for any setting you want.

N_CONTROLS_INVITED = 500
CASE_PARTICIPATION = 0.90      # same for every income group
CENSUS_TYPE = "conditional"    # "conditional" = p(B | healthy); "marginal" = p(B)

CHECK_BY_SIMULATION = True     # also run real simulated studies to compare
N_SIM = 500                  # simulated studies per setting for the check

# =====================================================================
#                          END OF INPUTS
# =====================================================================


def logit_slope(p):
    """d/dp of logit(p) = 1 / (p(1-p)). The delta method uses its square."""
    return 1.0 / (p * (1 - p))


def fpc(n_taken, n_total):
    """Finite population correction. Taking n of N people without
    replacement shrinks the variance by (N - n) / (N - 1). It matters
    here because the study takes 90% of ALL the NHANES cases."""
    return (n_total - n_taken) / (n_total - 1)


def variance_for_participation(B, W, Y, reply_rates):
    """
    Delta-method bias, SDs and correlation of the naive (N) and
    adjusted (A) log odds ratio errors for ONE study.
    """
    healthy = ~Y
    reply = np.asarray(reply_rates, dtype=float)

    # --- Population quantities, read straight from NHANES -------------
    N_i = np.array([(healthy & (B == i)).sum() for i in range(3)])   # healthy per group
    pi = np.array([W[healthy & (B == i)].mean() for i in range(3)])  # % smoked per group
    n_cases_all = Y.sum()
    p1 = W[Y].mean()                                                  # % smoked, cases
    if CENSUS_TYPE == "conditional":
        theta = N_i / N_i.sum()                                       # p(B | healthy)
    else:
        theta = np.array([(B == i).mean() for i in range(3)])         # p(B), everyone

    # --- Expected study sizes ------------------------------------------
    n_invited = min(N_CONTROLS_INVITED, int(0.5 * healthy.sum()))   # cap used in the main script
    K_i = n_invited * (N_i / N_i.sum()) * reply      # controls who reply, per group
    s = K_i / K_i.sum()                              # study share of each group
    n1 = CASE_PARTICIPATION * n_cases_all            # cases who take part

    # --- Expected control exposure for each estimator ------------------
    p0_true = W[healthy].mean()
    p0_naive = np.sum(s * pi)
    p0_adj = np.sum(theta * pi)

    # --- Variances on the probability scale -----------------------------
    # Within group i: Var(pi_hat_i) = pi_i(1-pi_i)/K_i x FPC
    v_i = pi * (1 - pi) / K_i * fpc(K_i, N_i)
    var_naive0 = np.sum(s**2 * v_i)
    var_adj0 = np.sum(theta**2 * v_i)    # theta comes from the whole sample: no extra noise
    cov0 = np.sum(theta * s * v_i)       # same controls feed both estimates
    var_p1 = p1 * (1 - p1) / n1 * fpc(n1, n_cases_all)

    # --- Delta method: log OR = logit(p1) - logit(p0) ---------------------
    var_case = var_p1 * logit_slope(p1) ** 2         # shared by both estimates
    var_N = var_case + var_naive0 * logit_slope(p0_naive) ** 2
    var_A = var_case + var_adj0 * logit_slope(p0_adj) ** 2
    cov_AN = var_case + cov0 * logit_slope(p0_naive) * logit_slope(p0_adj)

    logit = lambda p: np.log(p / (1 - p))
    true_log_or = logit(p1) - logit(p0_true)
    bias_N = (logit(p1) - logit(p0_naive)) - true_log_or
    bias_A = (logit(p1) - logit(p0_adj)) - true_log_or   # 0 with "conditional"

    return {
        "true_or": np.exp(true_log_or), "n_invited": n_invited,
        "K_i": K_i, "s": s, "theta": theta, "n1": n1,
        "bias_N": bias_N, "bias_A": bias_A,
        "sd_N": np.sqrt(var_N), "sd_A": np.sqrt(var_A),
        "corr": cov_AN / np.sqrt(var_N * var_A),
        "var_N": var_N, "var_A": var_A, "cov_AN": cov_AN,
    }


def prob_adjusted_further(r, draws=400_000):
    """P(|A| > |N|) when (A, N) are jointly normal with the moments in r."""
    rng = np.random.default_rng(0)
    mean = [r["bias_A"], r["bias_N"]]
    cov = [[r["var_A"], r["cov_AN"]], [r["cov_AN"], r["var_N"]]]
    A, N = rng.multivariate_normal(mean, cov, size=draws).T
    return np.mean(np.abs(A) > np.abs(N))


def simulate(B, W, Y, reply_rates):
    """Run real simulated studies with the main script's own code."""
    import bias_breaking_variable as bs
    bs.POPULATION_SIZE = len(B)
    bs.CENSUS_SAMPLE_SIZE = len(B)            # census = whole sample
    bs.N_CONTROLS_INVITED = min(N_CONTROLS_INVITED, int(0.5 * (~Y).sum()))
    bs.CONTROL_PARTICIPATION_BY_GROUP = list(reply_rates)
    bs.CASE_PARTICIPATION_BY_GROUP = [CASE_PARTICIPATION] * 3
    bs.CENSUS_TYPE = CENSUS_TYPE

    true = np.log(bs.odds_ratio(W[Y].mean(), W[~Y].mean()))
    theta = bs.census_weights(B, Y, disease_status=0)
    N, A = [], []
    for _ in range(N_SIM):
        (Bc, Wc), (Bk, Wk) = bs.run_study(B, W, Y)
        p1 = Wc.mean()
        N.append(np.log(bs.odds_ratio(p1, Wk.mean())) - true)
        A.append(np.log(bs.odds_ratio(p1, bs.adjusted_exposure(Bk, Wk, theta))) - true)
    N, A = np.array(N), np.array(A)
    return N.mean(), N.std(), A.std(), np.corrcoef(A, N)[0, 1], np.mean(np.abs(A) > np.abs(N))


def report(B, W, Y):
    for rates in PARTICIPATION_SETTINGS:
        r = variance_for_participation(B, W, Y, rates)
        print("=" * 66)
        print(f"Control participation (High, Middle, Low) = {rates}")
        print(f"True OR {r['true_or']:.2f} | cases in study {r['n1']:.0f} | "
              f"controls invited {r['n_invited']}")
        print(f"Expected controls replying per group K_i = {np.round(r['K_i']).astype(int)}")
        print(f"Study share s_i = {np.round(r['s'], 3)}   census theta_i = {np.round(r['theta'], 3)}")
        print(f"Adjusted weight theta_i^2 / s_i = {np.round(r['theta']**2 / r['s'], 3)}")
        print(f"{'':<10}{'bias':>8}{'SD':>8}")
        print(f"{'naive':<10}{r['bias_N']:>8.3f}{r['sd_N']:>8.3f}")
        print(f"{'adjusted':<10}{r['bias_A']:>8.3f}{r['sd_A']:>8.3f}")
        print(f"Correlation {r['corr']:.2f}")
        print(f"MSE: naive {r['bias_N']**2 + r['var_N']:.4f}, "
              f"adjusted {r['bias_A']**2 + r['var_A']:.4f}")
        print(f"P(adjusted further from truth), formula: {prob_adjusted_further(r):.1%}")
        if CHECK_BY_SIMULATION:
            bN, sN, sA, c, p = simulate(B, W, Y, rates)
            print(f"Simulation check ({N_SIM} studies): bias {bN:.3f}, SD naive {sN:.3f}, "
                  f"SD adjusted {sA:.3f}, corr {c:.2f}, P {p:.1%}")


if __name__ == "__main__":
    from nhanes_loader import load_nhanes
    B, W, Y = load_nhanes()
    report(B, W, Y)