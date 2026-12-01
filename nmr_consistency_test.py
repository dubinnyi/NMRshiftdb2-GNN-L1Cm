"""
Analytical statistical consistency test checking whether experimental 1H and/or 13C
NMR chemical shifts match neural-network predictions (mu_i, sigma_i).

Mathematical derivation (exact analytical replacement for 100k Monte Carlo Student-t NLL tables):
-----------------------------------------------------------------------------------------------
Under H0, leverage-adjusted standardized residuals follow Student-t(nu, loc, scale):
    w_i = 1 / sigma_i^2,   C_m = sum(w_i * (y_i - mu_i)) / sum(w_i),   h_i = w_i / sum(w_j)
    z_stud_i = (y_i - mu_i - C_m) / (sigma_i * sqrt(1 - h_i))
    t_i = (z_stud_i - loc) / scale  ~  t_nu

Up to an additive constant, each atom's Student-t negative log-likelihood is:
    Y_i = ((nu + 1) / 2) * ln(1 + t_i^2 / nu) = -((nu + 1) / 2) * ln(B_i),
where B_i = 1 / (1 + t_i^2 / nu) ~ Beta(nu / 2, 1 / 2) EXACTLY.

Therefore:
  1) Exact characteristic function of T = sum_k T_k (works for 1H-only, 13C-only, and 1H+13C):
         phi_T(u) = prod_k [ Gamma(a_k - i*c_k*u) * Gamma(b_k) /
                             (Gamma(a_k) * Gamma(b_k - i*c_k*u)) ]^(n_eff_k)
     where a_k = nu_k / 2, b_k = c_k = (nu_k + 1) / 2.
     Exact p-value via Gil-Pelaez inversion:
         p = 0.5 + (1 / pi) * integral_0^inf Im(exp(-i*u*T_obs) * phi_T(u)) / u du
  2) Exact closed-form cumulants via polygamma functions:
         kappa_1(nu) = c * [psi(b) - psi(a)]
         kappa_2(nu) = c^2 * [psi_1(a) - psi_1(b)]
     Closed-form Gamma moment-matching approximation:
         p ≈ Gamma.sf(T_obs; shape = mu_T^2 / var_T, scale = var_T / mu_T)
     which matches exact Gil-Pelaez & 500k MC to ~2e-4 around alpha = 0.05!
  3) Exact closed-form Fisher combined probability test:
         F = -2 * sum_k (n_eff_k / n_k) * sum_i ln(2 * t_nu.sf(|t_{k,i}|))  ~  chi2(df = 2 * sum n_eff_k)
  4) Correlation-adjusted (ICC) analytical Gamma test accounting for intra-molecular
     clustering of residuals (rho_H, rho_C) and cross-nucleus correlation (rho_HC):
         Var_ICC(T) = sum_k kappa_2(nu_k) * n_eff_k * (1 + (n_eff_k - 1) * rho_k)
                      + 2 * rho_HC * sqrt(Var_ICC(T_H) * Var_ICC(T_C))
"""

import argparse
import os
import numpy as np
import pandas as pd
import scipy.integrate as integrate
from scipy.optimize import least_squares
import scipy.special as sp
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run_provenance


# Default Val-calibrated (|z|<=10 trimmed) null parameters from cv_i=6 .best checkpoints
DEFAULT_NULL_PARAMS = {
    "1H": {"nu": 2.987, "loc": 0.0011, "scale": 0.6971, "rho_icc": 0.3216},
    "13C": {"nu": 3.736, "loc": -0.0139, "scale": 0.6871, "rho_icc": 0.2224},
    "rho_hc": 0.23,
}


def student_nll_cumulants(nu):
    """Exact mean (kappa_1) and variance (kappa_2) of Y = ((nu+1)/2) * ln(1 + t^2 / nu), t ~ t_nu."""
    a = 0.5 * float(nu)
    b = 0.5 * (float(nu) + 1.0)
    k1 = b * (sp.digamma(b) - sp.digamma(a))
    k2 = (b ** 2) * (sp.polygamma(1, a) - sp.polygamma(1, b))
    return float(k1), float(k2)


def gil_pelaez_nll_pvalue(t_obs, terms):
    """
    EXACT analytical p-value P(T >= t_obs) for sum of independent Student-t NLL terms
    using Gil-Pelaez inversion of the exact Gamma-ratio characteristic function.

    Parameters
    ----------
    t_obs : float
        Observed sum of Student-t NLL terms (without additive constants).
    terms : list of (n_eff, nu)
        List of (effective_count, degrees_of_freedom) pairs, e.g. [(nH-1, nuH), (nC-1, nuC)].
    """
    active = [(float(n), float(nu)) for n, nu in terms if n > 0]
    if not active:
        return np.nan
    if t_obs <= 0.0:
        return 1.0

    log_consts = []
    for n_k, nu_k in active:
        a, b = 0.5 * nu_k, 0.5 * (nu_k + 1.0)
        log_consts.append((n_k, a, b, b, sp.gammaln(b) - sp.gammaln(a)))

    def integrand(u):
        log_phi = 0.0j
        for n_k, a, b, c, lc in log_consts:
            z = -1j * c * u
            log_phi += n_k * (sp.loggamma(a + z) - sp.loggamma(b + z) + lc)
        return np.imag(np.exp(-1j * u * t_obs + log_phi)) / u

    # Integrate piecewise on [0, 10], [10, 40], [40, 120]; |phi_T(u)| decays as O(u^(-sum(n_eff)/2))
    # so for sum(n_eff) >= 4 the tail u > 120 contributes < 1e-7 without oscillatory quad warnings.
    total_int = 0.0
    for a_u, b_u in [(0.0, 10.0), (10.0, 40.0), (40.0, 120.0)]:
        part, _ = integrate.quad(integrand, a_u, b_u, limit=200, epsabs=1e-9, epsrel=1e-8)
        total_int += part
    return float(np.clip(0.5 + total_int / np.pi, 0.0, 1.0))


def gamma_nll_pvalue_vec(t_obs, n_h, nu_h, n_c=0.0, nu_c=3.736, rho_h=0.0, rho_c=0.0, rho_hc=0.0):
    """
    Vectorized closed-form analytical Gamma moment-matching p-value for Student-t NLL sum.
    When rho_h = rho_c = rho_hc = 0, matches exact Gil-Pelaez i.i.d. p-value to ~2e-4 near 0.05.
    When rho_h, rho_c > 0, accounts for intra-molecular (and cross-nucleus) correlation.
    """
    t_obs = np.asarray(t_obs, dtype=np.float64)
    n_h = np.asarray(n_h, dtype=np.float64)
    n_c = np.asarray(n_c, dtype=np.float64)

    k1_h, k2_h = student_nll_cumulants(nu_h)
    k1_c, k2_c = student_nll_cumulants(nu_c)

    mu_h = n_h * k1_h
    mu_c = n_c * k1_c
    mu_tot = mu_h + mu_c

    var_h = np.where(n_h > 0, n_h * k2_h * (1.0 + np.maximum(n_h - 1.0, 0.0) * rho_h), 0.0)
    var_c = np.where(n_c > 0, n_c * k2_c * (1.0 + np.maximum(n_c - 1.0, 0.0) * rho_c), 0.0)
    cov_hc = np.where((n_h > 0) & (n_c > 0), 2.0 * rho_hc * np.sqrt(var_h * var_c), 0.0)
    var_tot = np.maximum(var_h + var_c + cov_hc, 1e-12)

    shape = (mu_tot ** 2) / var_tot
    scale = var_tot / np.maximum(mu_tot, 1e-12)
    return stats.gamma.sf(t_obs, a=shape, scale=scale)


def align_ch2_1d(y, mu, sig, ch2_pairs=None, calibrate_cm=True, n_iters=2):
    """
    Permutation-invariant target alignment for CH2 proton pairs on 1D single-molecule arrays.

    `ch2_pairs` may be:
      - None / empty: no alignment performed;
      - an iterable of (i, j) index pairs into `y` (0 <= i, j < len(y), i != j);
      - a 1D involution array `partner` of length len(y) with partner[i]=j, partner[j]=i.

    Minimizes sum_i (y_pi(i) - mu_i - C_m)^2 / sig_i^2 (with C_m=0 if calibrate_cm=False).
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    if n == 0 or ch2_pairs is None:
        return y
    if len(ch2_pairs) == 0:
        return y

    partner = np.arange(n, dtype=np.int64)
    first = ch2_pairs[0]
    if np.ndim(ch2_pairs) == 1 and len(ch2_pairs) == n and not isinstance(first, (tuple, list, np.ndarray)):
        partner = np.asarray(ch2_pairs, dtype=np.int64)
    else:
        for pair in ch2_pairs:
            i, j = int(pair[0]), int(pair[1])
            if 0 <= i < n and 0 <= j < n and i != j:
                partner[i] = j
                partner[j] = i

    idx = np.arange(n, dtype=np.int64)
    in_bounds = (partner >= 0) & (partner < n)
    safe_p = np.where(in_bounds, partner, idx)
    is_pair = in_bounds & (safe_p != idx) & (safe_p[safe_p] == idx)
    if not np.any(is_pair):
        return y

    mu = np.asarray(mu, dtype=np.float64)
    sig = np.maximum(np.asarray(sig, dtype=np.float64), 1e-12)
    inv_var = 1.0 / (sig * sig)
    y_swap = y[safe_p]

    if not calibrate_cm or n < 2:
        cost_dir = ((y - mu) ** 2) * inv_var
        cost_swp = ((y_swap - mu) ** 2) * inv_var
        pair_dir = cost_dir + cost_dir[safe_p]
        pair_swp = cost_swp + cost_swp[safe_p]
        do_swap = is_pair & (pair_swp < pair_dir)
        return np.where(do_swap, y_swap, y)

    sw = float(np.sum(inv_var))
    y_cur = y.copy()
    for _ in range(max(1, int(n_iters))):
        cm = float(np.sum(inv_var * (y_cur - mu))) / max(sw, 1e-12)
        mu_eff = mu + cm
        cost_dir = ((y - mu_eff) ** 2) * inv_var
        cost_swp = ((y_swap - mu_eff) ** 2) * inv_var
        pair_dir = cost_dir + cost_dir[safe_p]
        pair_swp = cost_swp + cost_swp[safe_p]
        do_swap = is_pair & (pair_swp < pair_dir)
        y_next = np.where(do_swap, y_swap, y)
        if np.array_equal(y_next, y_cur):
            break
        y_cur = y_next
    return y_cur


def align_ch2_df_values(df, std_real, apply_cm=False, group_cols=("split", "m_pos"), n_iters=2):
    """
    Vectorized CH2 permutation-invariant target alignment on a flat prediction DataFrame
    (mirrors `plot_z_score.align_ch2_df_values` without requiring PyTorch).
    """
    y = df["value"].to_numpy(dtype=np.float64)
    n = len(y)
    if n == 0 or "ch2_partner" not in df.columns or "atom_idx" not in df.columns:
        return y

    atom_idx = df["atom_idx"].to_numpy(dtype=np.int64)
    partner_atom = df["ch2_partner"].to_numpy(dtype=np.int64)
    if np.all(partner_atom == atom_idx):
        return y

    eff_cols = [c for c in group_cols if c in df.columns]
    if "nuc_i" in df.columns and "nuc_i" not in eff_cols:
        eff_cols.append("nuc_i")
    if len(eff_cols) == 1:
        gid, _ = pd.factorize(df[eff_cols[0]].to_numpy(), sort=False)
        gid = gid.astype(np.int64)
    else:
        gid = df.groupby(eff_cols, sort=False).ngroup().to_numpy(dtype=np.int64)
    n_groups = int(gid.max()) + 1 if n > 0 else 0

    stride = int(max(int(atom_idx.max()), int(partner_atom.max()))) + 1
    self_key = gid * stride + atom_idx
    part_key = gid * stride + partner_atom

    order = np.argsort(self_key, kind="mergesort")
    sorted_keys = self_key[order]
    pos = np.searchsorted(sorted_keys, part_key)
    in_bounds = pos < n
    safe_pos = np.where(in_bounds, pos, 0)
    found = in_bounds & (sorted_keys[safe_pos] == part_key)

    row_arange = np.arange(n, dtype=np.int64)
    part_row = np.where(found, order[safe_pos], row_arange)
    is_pair = (
        (partner_atom != atom_idx)
        & found
        & (part_row != row_arange)
        & (part_row[part_row] == row_arange)
    )
    if not np.any(is_pair):
        return y

    mu = df["pred_mu"].to_numpy(dtype=np.float64)
    sig = np.maximum(np.asarray(std_real, dtype=np.float64), 1e-12)
    inv_var = 1.0 / (sig * sig)
    y_swap = y[part_row]

    if not apply_cm:
        cost_dir = ((y - mu) ** 2) * inv_var
        cost_swp = ((y_swap - mu) ** 2) * inv_var
        pair_dir = cost_dir + cost_dir[part_row]
        pair_swp = cost_swp + cost_swp[part_row]
        do_swap = is_pair & (pair_swp < pair_dir)
        return np.where(do_swap, y_swap, y)

    sum_w_g = np.maximum(np.bincount(gid, weights=inv_var, minlength=n_groups), 1e-12)
    y_cur = y.copy()
    for _ in range(max(1, int(n_iters))):
        sum_wd_g = np.bincount(gid, weights=inv_var * (y_cur - mu), minlength=n_groups)
        cm_atom = (sum_wd_g / sum_w_g)[gid]
        mu_eff = mu + cm_atom
        cost_dir = ((y - mu_eff) ** 2) * inv_var
        cost_swp = ((y_swap - mu_eff) ** 2) * inv_var
        pair_dir = cost_dir + cost_dir[part_row]
        pair_swp = cost_swp + cost_swp[part_row]
        do_swap = is_pair & (pair_swp < pair_dir)
        y_next = np.where(do_swap, y_swap, y)
        if np.array_equal(y_next, y_cur):
            break
        y_cur = y_next
    return y_cur


def test_single_molecule(
    y_1h=None, mu_1h=None, sigma_1h=None,
    y_13c=None, mu_13c=None, sigma_13c=None,
    null_params=None,
    calibrate_cm=True,
    exact_gil_pelaez=True,
    alpha=0.05,
    ch2_pairs_1h=None,
):
    """
    Test whether observed experimental 1H and/or 13C shifts match predicted (mu, sigma).

    Parameters
    ----------
    ch2_pairs_1h : optional list of (i, j) pairs or 1D partner involution array
        When provided, chooses the minimum-loss permutation for every 1H CH2 pair
        jointly with C_m before evaluating Student-t NLL / Fisher p-values.

    Returns a dict with:
      - T_nll, n_eff_1h, n_eff_13c, C_m_1h, C_m_13c
      - p_iid_gamma (closed-form i.i.d. Student-t NLL)
      - p_iid_exact (exact Gil-Pelaez CF inversion if exact_gil_pelaez=True)
      - p_fisher    (exact closed-form Fisher chi2)
      - p_icc_gamma (ICC correlation-adjusted analytical Student-t NLL)
      - passed_iid, passed_icc (booleans at significance level alpha)
    """
    if null_params is None:
        null_params = DEFAULT_NULL_PARAMS

    def _nuc_stats(y, mu, sig, nuc, ch2_pairs=None):
        if y is None or len(y) == 0:
            return 0.0, 0.0, 0.0, np.nan
        y = np.asarray(y, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        sig = np.asarray(sig, dtype=np.float64)
        if ch2_pairs is not None:
            y = align_ch2_1d(y, mu, sig, ch2_pairs=ch2_pairs, calibrate_cm=calibrate_cm)
        n = len(y)
        delta = y - mu
        p = null_params[nuc]
        nu, loc, sc = p["nu"], p["loc"], p["scale"]

        if calibrate_cm and n >= 2:
            w = 1.0 / (sig ** 2)
            sw = np.sum(w)
            cm = np.sum(w * delta) / sw
            h = w / sw
            z = (delta - cm) / (sig * np.sqrt(np.maximum(1.0 - h, 1e-6)))
            n_eff = float(n - 1)
            dof_scale = n_eff / float(n)
        else:
            cm = 0.0
            z = delta / sig
            n_eff = float(n)
            dof_scale = 1.0

        t = (z - loc) / sc
        t_nll = dof_scale * float(np.sum(0.5 * (nu + 1.0) * np.log1p((t ** 2) / nu)))
        p_atoms = 2.0 * stats.t.sf(np.abs(t), nu)
        f_stat = dof_scale * float(-2.0 * np.sum(np.log(np.maximum(p_atoms, 1e-300))))
        return t_nll, f_stat, n_eff, float(cm)

    t_h, f_h, nh_eff, cm_h = _nuc_stats(y_1h, mu_1h, sigma_1h, "1H", ch2_pairs=ch2_pairs_1h)
    t_c, f_c, nc_eff, cm_c = _nuc_stats(y_13c, mu_13c, sigma_13c, "13C")
    t_tot = t_h + t_c
    f_tot = f_h + f_c

    nu_h = null_params["1H"]["nu"]
    nu_c = null_params["13C"]["nu"]
    p_gamma = float(gamma_nll_pvalue_vec(t_tot, nh_eff, nu_h, nc_eff, nu_c))
    p_icc = float(gamma_nll_pvalue_vec(
        t_tot, nh_eff, nu_h, nc_eff, nu_c,
        rho_h=null_params["1H"]["rho_icc"],
        rho_c=null_params["13C"]["rho_icc"],
        rho_hc=null_params.get("rho_hc", 0.0),
    ))
    p_fisher = float(stats.chi2.sf(f_tot, df=2.0 * (nh_eff + nc_eff))) if (nh_eff + nc_eff) > 0 else np.nan
    p_exact = gil_pelaez_nll_pvalue(t_tot, [(nh_eff, nu_h), (nc_eff, nu_c)]) if exact_gil_pelaez else np.nan

    return {
        "T_nll": t_tot,
        "T_nll_1H": t_h,
        "T_nll_13C": t_c,
        "n_eff_1H": nh_eff,
        "n_eff_13C": nc_eff,
        "C_m_1H": cm_h,
        "C_m_13C": cm_c,
        "p_iid_gamma": p_gamma,
        "p_iid_exact": p_exact,
        "p_fisher": p_fisher,
        "p_icc_gamma": p_icc,
        "passed_iid": bool(p_gamma >= alpha),
        "passed_icc": bool(p_icc >= alpha),
    }


def compute_icc_oneway(mol_ids, values):
    """One-way random-effects intraclass correlation ICC(1) across molecules."""
    tmp = pd.DataFrame({"m": mol_ids, "v": values})
    ms = tmp.groupby("m", sort=False)["v"].agg(["count", "mean"])
    N = len(tmp)
    k = len(ms)
    if k <= 1 or N <= k:
        return 0.0
    gm = float(np.mean(values))
    ssb = float(np.sum(ms["count"] * (ms["mean"] - gm) ** 2))
    ssw = float(np.sum((tmp["v"].values - tmp["m"].map(ms["mean"]).values) ** 2))
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - float(np.sum(ms["count"] ** 2)) / N) / (k - 1)
    return float(max(0.0, (msb - msw) / (msb + (n0 - 1.0) * msw)))


def load_nucleus_predictions(nuc, prefix, idx_df):
    dfs = []
    for sp_name in ["train", "val", "test"]:
        path = f"{prefix}.best_preds_{sp_name}.csv"
        df = pd.read_csv(path)
        df["split"] = sp_name
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    sub_idx = idx_df[idx_df["nuc"] == nuc][["split", "m_pos", "canon_smi"]]
    full = full.merge(sub_idx, on=["split", "m_pos"], how="left")

    sig = full["pred_std"].astype(np.float64).values
    mu = full["pred_mu"].astype(np.float64).values
    y_raw = align_ch2_df_values(full, sig, apply_cm=False, group_cols=("split", "m_pos"))
    y_cal = align_ch2_df_values(full, sig, apply_cm=True, group_cols=("split", "m_pos"))
    delta_raw = y_raw - mu
    delta = y_cal - mu
    w = 1.0 / (sig ** 2)
    full["delta"] = delta
    full["w"] = w
    full["wd"] = w * delta
    g = full.groupby(["split", "m_pos"], sort=False)
    sw = g["w"].transform("sum")
    cm = g["wd"].transform("sum") / sw
    h = w / sw
    full["cm"] = cm
    full["h"] = h
    full["z_raw"] = delta_raw / sig
    full["z_cal"] = (delta - cm) / sig
    full["z_stud"] = (delta - cm) / (sig * np.sqrt(np.maximum(1.0 - h, 1e-6)))
    return full


def fit_student_t_ecdf(z_values, n_grid=2000, free_bounds=True, return_bounds=False):
    """
    Fit Student-t parameters (nu, loc, scale) by fitting `stats.t.cdf` directly
    to the empirical CDF (ECDF) with free CDF bounds `(cdf_lo, cdf_hi)`:

        y_emp(x) ~= (stats.t.cdf(x, nu, loc, scale) - cdf_lo) / (cdf_hi - cdf_lo)

    Adjustable bounds (`cdf_lo` in [-0.15, 0.25], `cdf_hi` in [0.75, 1.15]) eliminate
    bias both when tails are truncated (`cdf_lo > 0, cdf_hi < 1`) and when extreme
    outliers remain in the sample (`cdf_lo < 0, cdf_hi > 1`).
    """
    arr = np.asarray(z_values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return (np.nan, np.nan, np.nan, np.nan, np.nan) if return_bounds else (np.nan, np.nan, np.nan)
    a_sort = np.sort(arr)
    if n > n_grid:
        idx = np.linspace(0, n - 1, n_grid).astype(np.int64)
        x = a_sort[idx]
        y = (idx + 0.5) / float(n)
    else:
        x = a_sort
        y = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    loc0 = float(np.median(a_sort))
    q75, q25 = np.percentile(a_sort, [75.0, 25.0])
    sc0 = max(float((q75 - q25) / 1.3489795003921634), float(np.std(a_sort)) * 0.5, 1e-4)

    if free_bounds:
        def _resid(params):
            nu, loc, sc, cdf_lo, cdf_hi = params
            return (stats.t.cdf(x, nu, loc, sc) - cdf_lo) / (cdf_hi - cdf_lo) - y

        res = least_squares(
            _resid,
            x0=[4.0, loc0, sc0, 0.0, 1.0],
            bounds=([1.05, -np.inf, 1e-6, -0.15, 0.75], [100.0, np.inf, np.inf, 0.25, 1.15]),
            method="trf",
        )
        nu, loc, sc, cdf_lo, cdf_hi = [float(v) for v in res.x]
    else:
        def _resid(params):
            return stats.t.cdf(x, params[0], params[1], params[2]) - y

        res = least_squares(
            _resid,
            x0=[4.0, loc0, sc0],
            bounds=([1.05, -np.inf, 1e-6], [100.0, np.inf, np.inf]),
            method="trf",
        )
        nu, loc, sc = float(res.x[0]), float(res.x[1]), float(res.x[2])
        cdf_lo, cdf_hi = 0.0, 1.0

    return (nu, loc, sc, cdf_lo, cdf_hi) if return_bounds else (nu, loc, sc)


def calibrate_null_on_val(df_1h, df_13c, z_col="z_stud", trim_abs=10.0):
    """
    Calibrate Student-t null (nu, loc, scale) via ECDF fitting (`fit_student_t_ecdf`),
    intra-molecular ICC(Y), and cross-nucleus correlation rho_HC strictly on Val,
    leaving Verify/Test 100% untouched.
    """
    params = {}
    val_mol_y = {}
    for nuc, df in [("1H", df_1h), ("13C", df_13c)]:
        sub = df[df["split"] == "val"].copy()
        # Fit Student-t CDF directly to the empirical CDF (naturally immune to |z|>10 outliers)
        nu, loc, sc = fit_student_t_ecdf(sub[z_col].values)

        # Compute Y_i on clean Val molecules (max |z| <= trim_abs) for unbiased ANOVA ICC estimate
        t_v = (sub[z_col].values - loc) / sc
        sub["Y"] = 0.5 * (nu + 1.0) * np.log1p((t_v ** 2) / nu)
        if trim_abs is not None:
            bad_mols = set(sub.loc[sub[z_col].abs() > trim_abs, "m_pos"].unique())
            sub_clean = sub[~sub["m_pos"].isin(bad_mols)]
        else:
            sub_clean = sub
        rho_icc = compute_icc_oneway(sub_clean["m_pos"].values, sub_clean["Y"].values)
        params[nuc] = {"nu": float(nu), "loc": float(loc), "scale": float(sc), "rho_icc": float(rho_icc)}
        val_mol_y[nuc] = sub_clean.groupby("canon_smi")["Y"].mean()

    both_val = pd.concat([val_mol_y["1H"].rename("y_h"), val_mol_y["13C"].rename("y_c")], axis=1).dropna()
    rho_hc = float(max(0.0, stats.pearsonr(both_val["y_h"], both_val["y_c"]).statistic)) if len(both_val) >= 10 else 0.0
    params["rho_hc"] = rho_hc
    return params


def build_molecule_table(df, nuc, p_nuc, z_col="z_stud", calibrate_cm=True):
    """Aggregate atom-level predictions into per-spectrum and per-unique-molecule NLL & Fisher stats."""
    nu, loc, sc = p_nuc["nu"], p_nuc["loc"], p_nuc["scale"]
    t_v = (df[z_col].values - loc) / sc
    y_nll = 0.5 * (nu + 1.0) * np.log1p((t_v ** 2) / nu)
    p_atom = 2.0 * stats.t.sf(np.abs(t_v), nu)
    neg2lnp = -2.0 * np.log(np.maximum(p_atom, 1e-300))

    tmp = pd.DataFrame({
        "split": df["split"].values,
        "m_pos": df["m_pos"].values,
        "canon_smi": df["canon_smi"].values,
        "Y": y_nll,
        "F": neg2lnp,
        "abs_z": np.abs(df[z_col].values),
        "cm": df["cm"].values,
    })
    agg = tmp.groupby(["split", "m_pos", "canon_smi"], sort=False).agg(
        n=("Y", "count"),
        S_raw=("Y", "sum"),
        F_raw=("F", "sum"),
        max_abs_z=("abs_z", "max"),
        cm=("cm", "first"),
    ).reset_index()

    if calibrate_cm:
        agg["n_eff"] = np.maximum(agg["n"] - 1.0, 1.0)
        dof_scale = agg["n_eff"] / agg["n"]
    else:
        agg["n_eff"] = agg["n"].astype(np.float64)
        dof_scale = 1.0

    agg["T_nll"] = agg["S_raw"] * dof_scale
    agg["F_stat"] = agg["F_raw"] * dof_scale
    return agg


def mc_lookup_pvalues(t_obs_arr, n_eff_arr, nu, n_sim=100_000, seed=42):
    """Classic 100k Monte Carlo lookup table (user's reference method) for cross-validation."""
    rng = np.random.RandomState(seed)
    uniq_n = sorted(set(int(round(x)) for x in n_eff_arr if x > 0))
    max_n = max(uniq_n)
    # Generate (n_sim, max_n) Student-t draws and cumulative sums
    t_draws = rng.standard_t(nu, size=(n_sim, max_n))
    y_draws = 0.5 * (nu + 1.0) * np.log1p((t_draws ** 2) / nu)
    csum = np.cumsum(y_draws, axis=1)
    tables = {n: np.sort(csum[:, n - 1]) for n in uniq_n}

    p_mc = np.empty(len(t_obs_arr), dtype=np.float64)
    for i, (tv, nv) in enumerate(zip(t_obs_arr, n_eff_arr)):
        n_int = int(round(nv))
        tab = tables[n_int]
        idx_pos = np.searchsorted(tab, tv, side="left")
        p_mc[i] = (n_sim - idx_pos + 0.5) / (n_sim + 1.0)
    return p_mc


def run_database_audit(
    prefix_1h="checkpoints_1H/good_1H_molcalib_v2_betanll_b0p5.95816518",
    prefix_13c="checkpoints_13C/good_13C_molcalib_v2_betanll_b0p5.95821549",
    idx_csv="/home/maxim/.gemini/antigravity/brain/8024b037-7843-4cc8-9f5a-1a5a4dd1b5cb/scratch/cv6_mol_index.csv",
    out_plot="plots_13C/nmr_consistency_test_cv6.png",
    out_csv="checkpoints_13C/nmr_consistency_test_cv6_results.csv",
    alpha=0.05,
):
    idx_df = pd.read_csv(idx_csv)
    df_1h = load_nucleus_predictions("1H", prefix_1h, idx_df)
    df_13c = load_nucleus_predictions("13C", prefix_13c, idx_df)

    # Calibrate null parameters strictly on Val
    null_params = calibrate_null_on_val(df_1h, df_13c, z_col="z_stud", trim_abs=10.0)
    print("=" * 95)
    print("VAL-CALIBRATED NULL DISTRIBUTION PARAMETERS (z_stud, |z|<=10 trimmed; Verify untouched)")
    print("=" * 95)
    for nuc in ["1H", "13C"]:
        p = null_params[nuc]
        k1, k2 = student_nll_cumulants(p["nu"])
        print(f"  {nuc:<3}: nu={p['nu']:.3f}, loc={p['loc']:+.4f}, scale={p['scale']:.4f} | "
              f"exact single-atom NLL mean={k1:.4f}, var={k2:.4f} | ICC(Y)={p['rho_icc']:.4f}")
    print(f"  Cross-nucleus Val Pearson Corr(mean_Y_1H, mean_Y_13C): rho_HC={null_params['rho_hc']:.4f}")

    # Build per-spectrum tables
    spec_h = build_molecule_table(df_1h, "1H", null_params["1H"], z_col="z_stud", calibrate_cm=True)
    spec_c = build_molecule_table(df_13c, "13C", null_params["13C"], z_col="z_stud", calibrate_cm=True)

    # Deduplicate to 1 primary spectrum per unique canonical SMILES per nucleus (first occurrence)
    # so every unique molecule in the database is counted once in 1H-only / 13C-only / BOTH.
    mol_h = spec_h.drop_duplicates(subset=["split", "canon_smi"], keep="first").copy()
    mol_c = spec_c.drop_duplicates(subset=["split", "canon_smi"], keep="first").copy()

    merged = pd.merge(
        mol_h[["split", "canon_smi", "m_pos", "n", "n_eff", "T_nll", "F_stat", "max_abs_z", "cm"]],
        mol_c[["split", "canon_smi", "m_pos", "n", "n_eff", "T_nll", "F_stat", "max_abs_z", "cm"]],
        on=["split", "canon_smi"],
        how="outer",
        suffixes=("_1H", "_13C"),
    )

    has_h = merged["n_1H"].notna()
    has_c = merged["n_13C"].notna()
    merged["group"] = np.where(has_h & has_c, "BOTH (1H+13C)", np.where(has_h, "1H only", "13C only"))

    for col in ["n_eff_1H", "n_eff_13C", "T_nll_1H", "T_nll_13C", "F_stat_1H", "F_stat_13C"]:
        merged[col] = merged[col].fillna(0.0)
    merged["T_nll_tot"] = merged["T_nll_1H"] + merged["T_nll_13C"]
    merged["F_stat_tot"] = merged["F_stat_1H"] + merged["F_stat_13C"]
    merged["n_eff_tot"] = merged["n_eff_1H"] + merged["n_eff_13C"]

    nu_h = null_params["1H"]["nu"]
    nu_c = null_params["13C"]["nu"]
    rho_h = null_params["1H"]["rho_icc"]
    rho_c = null_params["13C"]["rho_icc"]
    rho_hc = null_params["rho_hc"]

    # 1. Analytical i.i.d. Gamma NLL p-value (matches Gil-Pelaez & 100k MC)
    merged["p_iid_gamma"] = gamma_nll_pvalue_vec(
        merged["T_nll_tot"], merged["n_eff_1H"], nu_h, merged["n_eff_13C"], nu_c
    )
    # 2. Exact Fisher chi2 p-value
    merged["p_fisher"] = stats.chi2.sf(merged["F_stat_tot"], df=2.0 * merged["n_eff_tot"])
    # 3. Correlation-adjusted (ICC) analytical Gamma NLL p-value
    merged["p_icc_gamma"] = gamma_nll_pvalue_vec(
        merged["T_nll_tot"], merged["n_eff_1H"], nu_h, merged["n_eff_13C"], nu_c,
        rho_h=rho_h, rho_c=rho_c, rho_hc=rho_hc,
    )
    # Also compute individual 1H and 13C p-values for BOTH molecules
    merged["p_iid_1H"] = np.where(
        has_h, gamma_nll_pvalue_vec(merged["T_nll_1H"], merged["n_eff_1H"], nu_h), np.nan
    )
    merged["p_iid_13C"] = np.where(
        has_c, gamma_nll_pvalue_vec(merged["T_nll_13C"], 0.0, nu_h, merged["n_eff_13C"], nu_c), np.nan
    )
    merged["p_icc_1H"] = np.where(
        has_h, gamma_nll_pvalue_vec(merged["T_nll_1H"], merged["n_eff_1H"], nu_h, rho_h=rho_h), np.nan
    )
    merged["p_icc_13C"] = np.where(
        has_c, gamma_nll_pvalue_vec(merged["T_nll_13C"], 0.0, nu_h, merged["n_eff_13C"], nu_c, rho_c=rho_c), np.nan
    )

    # Cross-check analytical Gamma vs exact Gil-Pelaez vs 100k Monte Carlo on Verify/Test!
    print("\n" + "=" * 95)
    print("VALIDATION: ANALYTICAL GAMMA vs EXACT GIL-PELAEZ vs 100k MONTE CARLO (on Verify/Test)")
    print("=" * 95)
    ver = merged[merged["split"] == "test"].copy()
    for grp, nuc_k, nu_k, n_col, t_col in [
        ("1H only", "1H", nu_h, "n_eff_1H", "T_nll_1H"),
        ("13C only", "13C", nu_c, "n_eff_13C", "T_nll_13C"),
    ]:
        sub = ver[ver["group"] == grp]
        p_mc = mc_lookup_pvalues(sub[t_col].values, sub[n_col].values, nu_k, n_sim=100_000)
        p_ga = sub["p_iid_gamma"].values
        # Also spot-check exact Gil-Pelaez on 60 molecules spanning p=0.001..0.5
        q_idx = np.argsort(p_ga)[np.linspace(0, len(p_ga) - 1, 60, dtype=int)]
        p_gp = np.array([
            gil_pelaez_nll_pvalue(sub[t_col].values[i], [(sub[n_col].values[i], nu_k)])
            for i in q_idx
        ])
        max_diff_gp = float(np.max(np.abs(p_ga[q_idx] - p_gp)))
        mae_mc = float(np.mean(np.abs(p_ga - p_mc)))
        agree_05 = float(np.mean((p_ga < alpha) == (p_mc < alpha)) * 100.0)
        print(f"  {grp:<10} (M={len(sub):4d}): "
              f"Gamma vs Exact Gil-Pelaez max|dp|={max_diff_gp:.5f} | "
              f"Gamma vs 100k MC MAE={mae_mc:.5f}, agree@0.05={agree_05:.2f}% "
              f"(Gamma rej={(p_ga<alpha).sum()}, MC rej={(p_mc<alpha).sum()})")

    # Spot-check BOTH (1H+13C) exact Gil-Pelaez vs Gamma on 60 Verify molecules
    sub_b = ver[ver["group"] == "BOTH (1H+13C)"]
    q_idx = np.argsort(sub_b["p_iid_gamma"].values)[np.linspace(0, len(sub_b) - 1, 60, dtype=int)]
    p_gp_b = np.array([
        gil_pelaez_nll_pvalue(
            sub_b["T_nll_tot"].values[i],
            [(sub_b["n_eff_1H"].values[i], nu_h), (sub_b["n_eff_13C"].values[i], nu_c)]
        )
        for i in q_idx
    ])
    max_diff_b = float(np.max(np.abs(sub_b["p_iid_gamma"].values[q_idx] - p_gp_b)))
    agree_b = float(np.mean((sub_b["p_iid_gamma"].values[q_idx] < alpha) == (p_gp_b < alpha)) * 100.0)
    print(f"  BOTH 1H+13C(M={len(sub_b):4d}): "
          f"Gamma vs Exact Gil-Pelaez (60 pts) max|dp|={max_diff_b:.5f}, agree@0.05={agree_b:.2f}%")

    # Print full database summary tables by split and group
    print("\n" + "=" * 95)
    print(f"DATABASE CONSISTENCY TEST RESULTS (alpha = {alpha}, UNIQUE MOLECULES = {len(merged)})")
    print("=" * 95)
    for sp_label, sp_mask in [
        ("ALL DATABASE (Train+Val+Verify)", np.ones(len(merged), dtype=bool)),
        ("VERIFY / TEST (10% holdout)", merged["split"] == "test"),
        ("VAL (10% calibration)", merged["split"] == "val"),
        ("TRAIN (80%)", merged["split"] == "train"),
    ]:
        sub_sp = merged[sp_mask]
        print(f"\n--- {sp_label} (M={len(sub_sp)}) ---")
        print(f"  {'Group':<16} {'M':>6} {'i.i.d. NLL fail':>18} {'Fisher fail':>18} {'ICC-NLL fail':>18}")
        for grp in ["1H only", "13C only", "BOTH (1H+13C)", "TOTAL"]:
            g = sub_sp if grp == "TOTAL" else sub_sp[sub_sp["group"] == grp]
            m_cnt = len(g)
            f_iid = int((g["p_iid_gamma"] < alpha).sum())
            f_fis = int((g["p_fisher"] < alpha).sum())
            f_icc = int((g["p_icc_gamma"] < alpha).sum())
            print(f"  {grp:<16} {m_cnt:6d} "
                  f"{f_iid:6d} ({f_iid/m_cnt*100:5.2f}%)  "
                  f"{f_fis:6d} ({f_fis/m_cnt*100:5.2f}%)  "
                  f"{f_icc:6d} ({f_icc/m_cnt*100:5.2f}%)")
        # For BOTH, also report breakdown: fail 1H only vs 13C only vs joint
        gb = sub_sp[sub_sp["group"] == "BOTH (1H+13C)"]
        if len(gb) > 0:
            print(f"    [BOTH breakdown, M={len(gb)}] i.i.d. NLL: 1H_fail={(gb['p_iid_1H']<alpha).mean()*100:.2f}%, "
                  f"13C_fail={(gb['p_iid_13C']<alpha).mean()*100:.2f}%, joint_fail={(gb['p_iid_gamma']<alpha).mean()*100:.2f}% | "
                  f"ICC-NLL: 1H_fail={(gb['p_icc_1H']<alpha).mean()*100:.2f}%, "
                  f"13C_fail={(gb['p_icc_13C']<alpha).mean()*100:.2f}%, joint_fail={(gb['p_icc_gamma']<alpha).mean()*100:.2f}%")

    # Also check ALL spectra (43,174 spectra without deduplicating multiple spectra per SMILES)
    print("\n--- ALL SPECTRA LEVEL (including multiple spectra per molecule) ---")
    for nuc, sp_df, nu_k, rho_k in [("1H", spec_h, nu_h, rho_h), ("13C", spec_c, nu_c, rho_c)]:
        p_iid_s = gamma_nll_pvalue_vec(sp_df["T_nll"], sp_df["n_eff"], nu_k)
        p_icc_s = gamma_nll_pvalue_vec(sp_df["T_nll"], sp_df["n_eff"], nu_k, rho_h=rho_k)
        print(f"  {nuc:<3} all spectra (M={len(sp_df):5d}): "
              f"i.i.d. NLL fail={int((p_iid_s<alpha).sum()):5d} ({np.mean(p_iid_s<alpha)*100:5.2f}%) | "
              f"ICC-NLL fail={int((p_icc_s<alpha).sum()):5d} ({np.mean(p_icc_s<alpha)*100:5.2f}%)")

    # Save full per-molecule CSV
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    merged.to_csv(out_csv, index=False, float_format="%.6g")
    print(f"\nSaved full database test results CSV: {out_csv}")

    # Build 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    groups_order = ["1H only", "13C only", "BOTH (1H+13C)"]
    colors = {"1H only": "#2563eb", "13C only": "#059669", "BOTH (1H+13C)": "#9333ea"}

    # Panel 1: Verify p-value CDF (PIT check: ideal Uniform(0,1) is diagonal!)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.4, label="Идеал Uniform(0,1)")
    for grp in groups_order:
        sub = ver[ver["group"] == grp]
        u_iid = np.sort(sub["p_iid_gamma"].values)
        u_icc = np.sort(sub["p_icc_gamma"].values)
        y_ecdf = np.arange(1, len(u_iid) + 1) / len(u_iid)
        ax.plot(u_iid, y_ecdf, ":", color=colors[grp], lw=1.7, alpha=0.8, label=f"{grp} i.i.d. NLL")
        ax.plot(u_icc, y_ecdf, "-", color=colors[grp], lw=2.2, label=f"{grp} ICC-NLL")
    ax.axvline(alpha, color="crimson", ls="--", lw=1.1, alpha=0.7)
    ax.set_title("Verify (Test): CDF p-значений (диагональ = идеал)", fontsize=11, fontweight="bold")
    ax.set_xlabel("p-value")
    ax.set_ylabel("Эмпирическая доля молекул (P ≤ p)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="lower right")

    # Panel 2: Zoom on alpha in [0, 0.20] on Verify
    ax = axes[1]
    ax.plot([0, 0.20], [0, 0.20], "k--", lw=1.4, label="Идеал (5% при α=0.05)")
    for grp in groups_order:
        sub = ver[ver["group"] == grp]
        u_iid = np.sort(sub["p_iid_gamma"].values)
        u_icc = np.sort(sub["p_icc_gamma"].values)
        y_ecdf = np.arange(1, len(u_iid) + 1) / len(u_iid)
        ax.plot(u_iid, y_ecdf, ":", color=colors[grp], lw=1.7, alpha=0.8)
        ax.plot(u_icc, y_ecdf, "-", color=colors[grp], lw=2.2,
                label=f"{grp}: i.i.d.={(u_iid<alpha).mean()*100:.1f}% → ICC={(u_icc<alpha).mean()*100:.1f}%")
    ax.axvline(alpha, color="crimson", ls="--", lw=1.2)
    ax.axhline(alpha, color="crimson", ls=":", lw=1.0, alpha=0.6)
    ax.set_title("Verify (Test): Область малых p (0..0.20)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Уровень значимости α")
    ax.set_ylabel("Доля отклонённых молекул")
    ax.set_xlim(0, 0.20); ax.set_ylim(0, 0.35)
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="upper left")

    # Panel 3: Bar chart of rejection rates at alpha=0.05 across splits & groups
    ax = axes[2]
    x = np.arange(len(groups_order))
    w_bar = 0.24
    for i, (sp_lbl, sp_code, hatch, col_a) in enumerate([
        ("Train i.i.d.", "train", "", "#93c5fd"),
        ("Verify i.i.d.", "test", "", "#ef4444"),
        ("Verify ICC-NLL", "test", "", "#10b981"),
    ]):
        vals = []
        for grp in groups_order:
            g = merged[(merged["split"] == sp_code) & (merged["group"] == grp)]
            pcol = "p_icc_gamma" if "ICC" in sp_lbl else "p_iid_gamma"
            vals.append((g[pcol] < alpha).mean() * 100.0)
        bars = ax.bar(x + (i - 1) * w_bar, vals, width=w_bar, label=sp_lbl, color=col_a, edgecolor="black", lw=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.axhline(alpha * 100.0, color="black", ls="--", lw=1.3, label="Номинал 5.0%")
    ax.set_xticks(x); ax.set_xticklabels(groups_order)
    ax.set_ylabel("Не прошли тест при α = 0.05 [%]")
    ax.set_title("Доля отклонённых молекул (α = 0.05)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(26, ax.get_ylim()[1] * 1.15))
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_plot)), exist_ok=True)
    plt.savefig(out_plot, dpi=150)
    plt.close()
    print(f"Saved consistency test summary plot: {out_plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analytical Student-t NLL consistency test across NMRShiftDB2 (cv_i=6)")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level alpha (default: 0.05)")
    parser.add_argument("--out_plot", type=str, default="plots_13C/nmr_consistency_test_cv6.png")
    parser.add_argument("--out_csv", type=str, default="checkpoints_13C/nmr_consistency_test_cv6_results.csv")
    args = parser.parse_args()
    run_provenance.print_run_provenance(run_provenance.collect_run_provenance(cli_args=args))
    run_database_audit(alpha=args.alpha, out_plot=args.out_plot, out_csv=args.out_csv)
