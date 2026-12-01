import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.optimize import least_squares
import torch
import argparse
import json
import re
from glob import glob

import graph_conv_many_nuc_util
from graph_conv_many_nuc_util import PredModel
import nets
import run_provenance
from i18n import _


def epoch_res_to_df(res, tgt_nucs):
    """
    Fast vectorized conversion of `run_epoch(..., return_pred=True)` dictionary output
    into a DataFrame matching `PredModel.pred` format (columns: pred_mu, pred_std,
    nuc_i, nuc, atom_idx, m_pos, value, and optional pred_std_alea/epi, ch2_partner).
    """
    pred_mu = res['pred_mu']
    pred_std = res['pred_std']
    pred_mask = res['pred_mask']
    pred_truth = res['pred_truth']
    pred_std_alea = res.get('pred_std_alea', None)
    pred_std_epi = res.get('pred_std_epi', None)
    pred_ch2_partner = res.get('pred_ch2_partner', None)

    dfs = []
    for nuc_i, nuc in enumerate(tgt_nucs):
        m_pos_idx, atom_idx = np.where(pred_mask[:, :, nuc_i] > 0)
        cols = {
            'pred_mu': pred_mu[m_pos_idx, atom_idx, nuc_i].astype(np.float64),
            'pred_std': pred_std[m_pos_idx, atom_idx, nuc_i].astype(np.float64),
            'nuc_i': nuc_i,
            'nuc': nuc,
            'atom_idx': atom_idx,
            'm_pos': m_pos_idx,
            'value': pred_truth[m_pos_idx, atom_idx, nuc_i].astype(np.float64),
        }
        if pred_std_alea is not None:
            cols['pred_std_alea'] = pred_std_alea[m_pos_idx, atom_idx, nuc_i].astype(np.float64)
        if pred_std_epi is not None:
            cols['pred_std_epi'] = pred_std_epi[m_pos_idx, atom_idx, nuc_i].astype(np.float64)
        if pred_ch2_partner is not None:
            cols['ch2_partner'] = pred_ch2_partner[m_pos_idx, atom_idx].astype(np.int64)
        dfs.append(pd.DataFrame(cols))

    if len(dfs) == 0:
        return pd.DataFrame(columns=['pred_mu', 'pred_std', 'nuc_i', 'nuc', 'atom_idx', 'm_pos', 'value'])
    return pd.concat(dfs, ignore_index=True)


def align_ch2_df_values(df, std_real, apply_cm=False, group_cols=('m_pos',), n_iters=2):
    """
    Vectorized CH2 permutation-invariant target alignment on a flat prediction DataFrame
    (matching `nets.align_ch2_targets` / `align_ch2_targets_calibrated` exactly).

    Requires a `ch2_partner` column containing each atom's CH2 partner `atom_idx`
    (or `atom_idx` itself for non-CH2 atoms). If absent, or if no active CH2 pairs
    exist (e.g., 13C or legacy CSVs), returns `df['value']` unchanged.
    """
    y = df['value'].to_numpy(dtype=np.float64)
    n = len(y)
    if n == 0 or 'ch2_partner' not in df.columns or 'atom_idx' not in df.columns:
        return y

    atom_idx = df['atom_idx'].to_numpy(dtype=np.int64)
    partner_atom = df['ch2_partner'].to_numpy(dtype=np.int64)
    if np.all(partner_atom == atom_idx):
        return y

    eff_cols = list(group_cols)
    if 'nuc_i' in df.columns and 'nuc_i' not in eff_cols:
        eff_cols.append('nuc_i')

    if len(eff_cols) == 1:
        gid, _ = pd.factorize(df[eff_cols[0]].to_numpy(), sort=False)
        gid = gid.astype(np.int64)
    else:
        gid = df.groupby(eff_cols, sort=False).ngroup().to_numpy(dtype=np.int64)
    n_groups = int(gid.max()) + 1 if n > 0 else 0

    stride = int(max(int(atom_idx.max()), int(partner_atom.max()))) + 1
    self_key = gid * stride + atom_idx
    part_key = gid * stride + partner_atom

    order = np.argsort(self_key, kind='mergesort')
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

    mu = df['pred_mu'].to_numpy(dtype=np.float64)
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


def fit_student_t_ecdf(z_values, n_grid=2000, free_bounds=True, return_bounds=False):
    """
    Fit Student-t parameters (nu, loc, scale) by fitting the theoretical CDF directly
    to the empirical CDF (ECDF) via nonlinear least squares (Cramer-von Mises L2):

        y_emp(x)  ~=  (stats.t.cdf(x, nu, loc, scale) - cdf_lo) / (cdf_hi - cdf_lo)

    When `free_bounds=True` (default), the lower and upper CDF asymptotes (`cdf_lo` in
    [-0.15, 0.25], `cdf_hi` in [0.75, 1.15]) are fitted jointly alongside (nu, loc, scale):
      - If tails are truncated/removed (e.g., 5% or 10% cut), `cdf_lo > 0` and `cdf_hi < 1`
        automatically absorb the removed tail mass so `nu` is NOT inflated upward.
      - If extreme outliers remain inside the sample (e.g., 1% misassignments at |z|>10),
        `cdf_lo < 0` and `cdf_hi > 1` absorb the outlier fraction so `nu` is NOT dragged down.

    Returns `(nu, loc, scale)` by default, or `(nu, loc, scale, cdf_lo, cdf_hi)` if
    `return_bounds=True`.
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
    iqr_sc = float((q75 - q25) / 1.3489795003921634)
    std_sc = float(np.std(a_sort))
    sc0 = max(iqr_sc, std_sc * 0.5, 1e-4)
    if not np.isfinite(sc0) or sc0 <= 0.0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan) if return_bounds else (np.nan, np.nan, np.nan)

    try:
        if free_bounds:
            def _resid(params):
                nu, loc, sc, cdf_lo, cdf_hi = params
                return (stats.t.cdf(x, nu, loc, sc) - cdf_lo) / (cdf_hi - cdf_lo) - y

            res = least_squares(
                _resid,
                x0=[4.0, loc0, sc0, 0.0, 1.0],
                bounds=([1.05, -np.inf, 1e-6, -0.15, 0.75], [100.0, np.inf, np.inf, 0.25, 1.15]),
                method='trf',
            )
            nu, loc, scale, cdf_lo, cdf_hi = [float(v) for v in res.x]
        else:
            def _resid(params):
                return stats.t.cdf(x, params[0], params[1], params[2]) - y

            res = least_squares(
                _resid,
                x0=[4.0, loc0, sc0],
                bounds=([1.05, -np.inf, 1e-6], [100.0, np.inf, np.inf]),
                method='trf',
            )
            nu, loc, scale = float(res.x[0]), float(res.x[1]), float(res.x[2])
            cdf_lo, cdf_hi = 0.0, 1.0

        if np.isfinite(nu) and np.isfinite(loc) and np.isfinite(scale):
            return (nu, loc, scale, cdf_lo, cdf_hi) if return_bounds else (nu, loc, scale)
    except Exception:
        pass

    # Safe fallback if ECDF optimizer encounters a degenerate input
    try:
        nu, loc, scale = stats.t.fit(a_sort[:50000] if n > 50000 else a_sort)
        return (float(nu), float(loc), float(scale), 0.0, 1.0) if return_bounds else (float(nu), float(loc), float(scale))
    except Exception:
        return (np.nan, np.nan, np.nan, np.nan, np.nan) if return_bounds else (np.nan, np.nan, np.nan)


def analyze_and_plot_z(z_values, title_prefix, axes, n_atoms=None, n_mols=None, filename=""):
    z_values = z_values[np.isfinite(z_values)]
    if len(z_values) < 5:
        print(_("[{title_prefix}] WARNING: z-score array is empty (model weights may contain NaN). Skipping plot.",
                title_prefix=title_prefix))
        return

    nu, loc, scale, cdf_lo, cdf_hi = fit_student_t_ecdf(z_values, free_bounds=True, return_bounds=True)
    print(f"[{title_prefix}] Z-score t-Student ECDF fit: nu (df) = {nu:.2f}, loc = {loc:.4f}, scale = {scale:.4f}, cdf_bounds = [{cdf_lo:+.4f}, {cdf_hi:.4f}]")

    x = np.linspace(-8, 8, 1000)
    pdf_t = stats.t.pdf(x, nu, loc, scale)
    cdf_t = np.clip((stats.t.cdf(x, nu, loc, scale) - cdf_lo) / (cdf_hi - cdf_lo), 0.0, 1.0)
    pdf_norm = stats.norm.pdf(x, 0, 1)
    cdf_norm = stats.norm.cdf(x, 0, 1)

    ax_hist, ax_cdf = axes

    in_range = (z_values >= -8) & (z_values <= 8)
    if np.any(in_range):
        ax_hist.hist(z_values[in_range], bins=200, range=(-8, 8), density=True, alpha=0.5, color='gray',
                     label=_("Data (z)"))
    ax_hist.plot(x, pdf_t, 'b-', lw=2,
                 label=_("Student-t\n(df={nu:.2f}, loc={loc:.4f}, scale={scale:.4f})",
                         nu=nu, loc=loc, scale=scale))
    ax_hist.plot(x, pdf_norm, 'r--', lw=2, label=_("Ideal: N(0,1)"))

    counts_str = (
        _(" ({n_atoms} atoms, {n_mols} molecules)", n_atoms=n_atoms, n_mols=n_mols)
        if (n_atoms is not None and n_mols is not None) else ""
    )
    prefix_str = f"{filename}\n" if filename else ""
    ax_hist.set_title(
        _("{prefix_str}{title_prefix}: Z-score Histogram{counts_str}",
          prefix_str=prefix_str, title_prefix=title_prefix, counts_str=counts_str),
        fontsize=10
    )
    ax_hist.set_xlabel('z = (y - mu) / sigma')
    ax_hist.set_ylabel(_("Probability Density"))
    ax_hist.set_xlim(-8, 8)
    ax_hist.grid(alpha=0.3)
    ax_hist.legend(loc='upper right')

    x_sort = np.sort(z_values)
    y_ecdf = np.arange(1, len(x_sort) + 1) / len(x_sort)
    mask = (x_sort >= -8) & (x_sort <= 8)

    ax_cdf.plot(x_sort[mask], y_ecdf[mask], color='gray', lw=2, label=_("Empirical CDF"))
    ax_cdf.plot(x, cdf_t, 'b-', lw=2, label=_("Student-t CDF"))
    ax_cdf.plot(x, cdf_norm, 'r--', lw=2, label=_("Ideal: N(0,1) CDF"))
    ax_cdf.set_title(_("{title_prefix}: Cumulative Distribution (CDF)", title_prefix=title_prefix), fontsize=10)
    ax_cdf.set_xlabel('z = (y - mu) / sigma')
    ax_cdf.set_ylabel(_("Probability (P(X < z))"))
    ax_cdf.set_xlim(-8, 8)
    ax_cdf.grid(alpha=0.3)
    ax_cdf.legend(loc='lower right')


def plot_stats(sigma_vals, cm_vals, title_prefix, axes, std_reg, filename=""):
    ax_sigma, ax_cm = axes

    sigma_vals = sigma_vals[np.isfinite(sigma_vals)]
    if len(sigma_vals) == 0:
        return

    q_high_sigma = np.percentile(sigma_vals, 99) if len(sigma_vals) > 0 else 1.0
    filtered_sigma = sigma_vals[sigma_vals <= (q_high_sigma * 1.5)] if len(sigma_vals) > 0 else sigma_vals

    ax_sigma.hist(filtered_sigma, bins=100, color='teal', alpha=0.7)
    mean_sigma = np.mean(sigma_vals) if len(sigma_vals) > 0 else 0.0
    ax_sigma.axvline(mean_sigma, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_sigma:.3f}')
    ax_sigma.axvline(std_reg, color='black', linestyle='dotted', linewidth=2, label=f'Min Reg: {std_reg:.3f}')

    prefix_str = f"{filename}\n" if filename else ""
    ax_sigma.set_title(
        _("{prefix_str}{title_prefix}: Sigma Distribution [ppm]",
          prefix_str=prefix_str, title_prefix=title_prefix),
        fontsize=10
    )
    ax_sigma.set_xlabel(_("Predicted Uncertainty (sigma) [ppm]"))
    ax_sigma.set_ylabel(_("Frequency (atoms)"))
    ax_sigma.grid(alpha=0.3)
    ax_sigma.legend(loc='upper right')

    unique_cm = np.unique(cm_vals[~np.isnan(cm_vals)])
    q_low, q_high = np.percentile(unique_cm, [1, 99]) if len(unique_cm) > 1 else (-1, 1)
    filtered_cm = unique_cm[(unique_cm >= q_low) & (unique_cm <= q_high)] if len(unique_cm) > 1 else unique_cm

    ax_cm.hist(filtered_cm, bins=100, color='orange', alpha=0.7)
    mean_cm = np.mean(filtered_cm) if len(filtered_cm) > 0 else 0.0
    std_cm = np.std(filtered_cm) if len(filtered_cm) > 0 else 0.0

    ax_cm.axvline(mean_cm, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_cm:.3f}')
    ax_cm.set_title(
        _("{title_prefix}: Per-Molecule Shift (C_m) [ppm] [1-99 percentile]", title_prefix=title_prefix),
        fontsize=10
    )
    ax_cm.set_xlabel('C_m [ppm]')
    ax_cm.set_ylabel(_("Frequency (molecules)"))
    ax_cm.text(0.05, 0.95, f'Std: {std_cm:.3f}', transform=ax_cm.transAxes,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax_cm.grid(alpha=0.3)
    ax_cm.legend(loc='upper right')


def process_predictions(res_df, std_reg, apply_cm, spect_set='13C', loss_type='nolog'):
    """
    Convert predicted uncertainty values into physical ppm units and compute
    per-molecule calibration shifts C_m and Z-scores.
    - For legacy 'nolog': pred_std is raw ReLU output -> (pred_std + std_reg) * (mu_scale / std_scale).
    - For 'beta_nll': pred_std is already physical sqrt(var) in ppm (with min_var = min_error^2 built in).
    """
    pred_mu_real = res_df['pred_mu'].astype(np.float64)
    if loss_type == 'beta_nll':
        pred_std_real = res_df['pred_std'].astype(np.float64)
        std_reg_real = float(std_reg)
    else:
        if spect_set == '1H':
            mu_scale = 0.05
            std_scale = 10.0
        else:
            mu_scale = 1.0
            std_scale = 1.0

        pred_std_real = (res_df['pred_std'].astype(np.float64) + std_reg) * (mu_scale / std_scale)
        std_reg_real = std_reg * (mu_scale / std_scale)

    std_align = np.maximum(pred_std_real.values, float(std_reg_real)) if loss_type == 'beta_nll' else pred_std_real.values
    y_aligned = align_ch2_df_values(res_df, std_align, apply_cm=apply_cm)

    res_df = res_df.copy()
    res_df['w'] = 1.0 / (pred_std_real ** 2)
    delta = y_aligned - pred_mu_real
    res_df['weighted_delta'] = delta * res_df['w']
    c_m_series = res_df.groupby('m_pos')['weighted_delta'].sum() / res_df.groupby('m_pos')['w'].sum()
    res_df['computed_c_m'] = res_df['m_pos'].map(c_m_series)

    c_m_to_apply = res_df['computed_c_m'] if apply_cm else 0.0

    res_df['calib_mu'] = pred_mu_real + c_m_to_apply
    res_df['z'] = (y_aligned - res_df['calib_mu']) / pred_std_real

    z_clean = res_df['z'].replace([np.inf, -np.inf], np.nan).dropna().values
    sigma_clean = pred_std_real.dropna().values
    cm_clean = res_df['computed_c_m'].values

    n_atoms = len(res_df)
    n_mols = res_df['m_pos'].nunique()

    return z_clean, sigma_clean, cm_clean, n_atoms, n_mols, std_reg_real


def compute_and_append_epoch_metrics(res_train_df, res_test_df, epoch_i,
                                     std_reg, protocol, spect_set,
                                     cm_norm="L2", lambda_penalty=0.0,
                                     metrics_csv_path=None,
                                     loss_type="nolog", beta=0.0,
                                     git_commit=""):
    """
    Compute comprehensive training monitoring metrics (MAE/RMSE before and after C_m calibration,
    exact Gaussian NLL for beta_nll or pseudo-NLL log_normal_nolog for nolog, C_m penalty,
    Sigma and C_m statistics, empirical 68%/95% coverage, Student-t parameters nu, loc, scale
    for raw and calibrated Z-scores, df divergence d_nu, and scale ratio ratio_sc)
    and append a summary row to the cumulative CSV file every 10 epochs.
    """
    if spect_set == '1H':
        mu_scale = 0.05
        std_scale = 10.0
    else:
        mu_scale = 1.0
        std_scale = 1.0

    row = {
        'epoch': int(epoch_i),
        'protocol': protocol,
        'loss_type': loss_type,
        'beta': float(beta),
        'cm_norm': cm_norm,
        'lambda_penalty': float(lambda_penalty),
    }
    if git_commit:
        row['git_commit'] = str(git_commit)

    for tag, df in [('tr', res_train_df), ('te', res_test_df)]:
        if len(df) == 0:
            continue
        if loss_type == 'beta_nll':
            std_real = df['pred_std'].astype(np.float64)
            std_align = np.maximum(std_real.values, float(std_reg))
        else:
            std_real = (df['pred_std'].astype(np.float64) + std_reg) * (mu_scale / std_scale)
            std_align = std_real.values
        pred_mu_s = df['pred_mu'].astype(np.float64)
        y_raw = align_ch2_df_values(df, std_align, apply_cm=False)
        y_cal = align_ch2_df_values(df, std_align, apply_cm=True)

        delta_raw = y_raw - pred_mu_s
        delta_for_cm = y_cal - pred_mu_s
        w = 1.0 / (std_real ** 2)

        df_tmp = pd.DataFrame({
            'm_pos': df['m_pos'],
            'wd': delta_for_cm * w,
            'w': w,
        })
        cm_per_mol = df_tmp.groupby('m_pos')['wd'].sum() / df_tmp.groupby('m_pos')['w'].sum()
        atom_cm = df['m_pos'].map(cm_per_mol)
        delta_cal = delta_for_cm - atom_cm

        z_raw = (delta_raw / std_real).replace([np.inf, -np.inf], np.nan).dropna().values
        z_cal = (delta_cal / std_real).replace([np.inf, -np.inf], np.nan).dropna().values

        nu_raw, loc_raw, sc_raw, cdf_lo_raw, cdf_hi_raw = fit_student_t_ecdf(z_raw, free_bounds=True, return_bounds=True)
        nu_cal, loc_cal, sc_cal, cdf_lo_cal, cdf_hi_cal = fit_student_t_ecdf(z_cal, free_bounds=True, return_bounds=True)

        if loss_type == 'beta_nll':
            # Exact unweighted Gaussian NLL in nats (Seitzer et al., Sec. 4.1)
            var_real = np.maximum(std_real ** 2, float(std_reg) ** 2)
            log_2pi = np.log(2.0 * np.pi)
            nll_raw = float((0.5 * (delta_raw ** 2 / var_real + np.log(var_real) + log_2pi)).mean())
            nll_cal = float((0.5 * (delta_cal ** 2 / var_real + np.log(var_real) + log_2pi)).mean())
        else:
            # Evaluate pseudo-NLL matching the original log_normal_nolog formulation:
            # element_wise = (y_sc - mu_sc)^2 / (2 * std_sc^2) + std_sc
            y_raw_sc = y_raw / mu_scale
            y_cal_sc = y_cal / mu_scale
            mu_raw_sc = pred_mu_s / mu_scale
            mu_cal_sc = (pred_mu_s + atom_cm) / mu_scale
            std_sc = (df['pred_std'].astype(np.float64) + std_reg) / std_scale

            nll_raw = float(((y_raw_sc - mu_raw_sc) ** 2 / (2.0 * (std_sc ** 2)) + std_sc).mean())
            nll_cal = float(((y_cal_sc - mu_cal_sc) ** 2 / (2.0 * (std_sc ** 2)) + std_sc).mean())

        cm_vals = cm_per_mol.dropna().values
        if str(cm_norm).upper() == 'L1':
            cm_norm_val = float(np.mean(np.abs(cm_vals))) if len(cm_vals) > 0 else 0.0
        else:
            cm_norm_val = float(np.mean(cm_vals ** 2)) if len(cm_vals) > 0 else 0.0

        pen_weighted = float(lambda_penalty) * cm_norm_val
        tot_loss = (nll_cal + pen_weighted) if protocol == 'molcalib' else nll_raw

        if len(cm_vals) > 1:
            q_low, q_high = np.percentile(cm_vals, [1, 99])
            cm_vals_99 = cm_vals[(cm_vals >= q_low) & (cm_vals <= q_high)]
            cm_std_99 = float(np.std(cm_vals_99)) if len(cm_vals_99) > 0 else np.nan
        else:
            cm_std_99 = float(np.std(cm_vals)) if len(cm_vals) > 0 else np.nan

        row[f'{tag}_mae'] = float(np.mean(np.abs(delta_raw)))
        row[f'{tag}_rmse'] = float(np.sqrt(np.mean(delta_raw ** 2)))
        row[f'{tag}_mae_cal'] = float(np.mean(np.abs(delta_cal)))
        row[f'{tag}_nll_raw'] = nll_raw
        row[f'{tag}_nll_cal'] = nll_cal
        row[f'{tag}_pen'] = pen_weighted
        row[f'{tag}_tot_loss'] = tot_loss
        row[f'{tag}_std_mean'] = float(np.mean(std_real))
        if 'pred_std_alea' in df.columns:
            row[f'{tag}_std_alea_mean'] = float(np.mean(df['pred_std_alea'].astype(np.float64)))
        if 'pred_std_epi' in df.columns:
            row[f'{tag}_std_epi_mean'] = float(np.mean(df['pred_std_epi'].astype(np.float64)))
        row[f'{tag}_cov68'] = float(np.mean(np.abs(z_raw) <= 1.0)) if len(z_raw) > 0 else np.nan
        row[f'{tag}_cov95'] = float(np.mean(np.abs(z_raw) <= 1.96)) if len(z_raw) > 0 else np.nan
        row[f'{tag}_cm_mean'] = float(np.mean(cm_vals)) if len(cm_vals) > 0 else np.nan
        row[f'{tag}_cm_std'] = float(np.std(cm_vals)) if len(cm_vals) > 0 else np.nan
        row[f'{tag}_cm_std_99'] = cm_std_99
        row[f'{tag}_nu_raw'] = float(nu_raw)
        row[f'{tag}_loc_raw'] = float(loc_raw)
        row[f'{tag}_sc_raw'] = float(sc_raw)
        row[f'{tag}_cdf_lo_raw'] = float(cdf_lo_raw)
        row[f'{tag}_cdf_hi_raw'] = float(cdf_hi_raw)
        row[f'{tag}_nu_cal'] = float(nu_cal)
        row[f'{tag}_loc_cal'] = float(loc_cal)
        row[f'{tag}_sc_cal'] = float(sc_cal)
        row[f'{tag}_cdf_lo_cal'] = float(cdf_lo_cal)
        row[f'{tag}_cdf_hi_cal'] = float(cdf_hi_cal)

    row['d_nu_cal'] = row.get('tr_nu_cal', np.nan) - row.get('te_nu_cal', np.nan)
    row['d_nu_raw'] = row.get('tr_nu_raw', np.nan) - row.get('te_nu_raw', np.nan)
    te_nu_cal_v = row.get('te_nu_cal', np.nan)
    te_nu_raw_v = row.get('te_nu_raw', np.nan)
    row['rel_d_nu_cal'] = (row['d_nu_cal'] / te_nu_cal_v) if (np.isfinite(te_nu_cal_v) and te_nu_cal_v > 0) else np.nan
    row['rel_d_nu_raw'] = (row['d_nu_raw'] / te_nu_raw_v) if (np.isfinite(te_nu_raw_v) and te_nu_raw_v > 0) else np.nan
    tr_sc_cal = row.get('tr_sc_cal', np.nan)
    te_sc_cal = row.get('te_sc_cal', np.nan)
    row['ratio_sc_cal'] = (te_sc_cal / tr_sc_cal) if (tr_sc_cal and np.isfinite(tr_sc_cal) and tr_sc_cal != 0) else np.nan

    if metrics_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(metrics_csv_path)), exist_ok=True)
        row_df = pd.DataFrame([row])
        write_header = not os.path.exists(metrics_csv_path)
        row_df.to_csv(metrics_csv_path, mode='a', header=write_header, index=False, float_format='%.6f')
        if loss_type == 'beta_nll':
            rel_key = 'rel_d_nu_cal' if protocol == 'molcalib' else 'rel_d_nu_raw'
            print(_("  [Metrics Ep {epoch_i:04d}] Appended metrics row to: {path} (te_mae={te_mae:.4f}, te_rmse={te_rmse:.4f}, te_nll={te_nll:.4f}, cov68={cov68:.3f}, cov95={cov95:.3f}, {rel_key}={rel_val:.3f})",
                    epoch_i=epoch_i, path=metrics_csv_path,
                    te_mae=row.get('te_mae', float('nan')),
                    te_rmse=row.get('te_rmse', float('nan')),
                    te_nll=row.get('te_nll_cal' if protocol == 'molcalib' else 'te_nll_raw', float('nan')),
                    cov68=row.get('te_cov68', float('nan')),
                    cov95=row.get('te_cov95', float('nan')),
                    rel_key=rel_key,
                    rel_val=row.get(rel_key, float('nan'))))
        else:
            print(_("  [Metrics Ep {epoch_i:04d}] Appended metrics row to: {path} (te_mae_cal={te_mae_cal:.4f}, d_nu_cal={d_nu_cal:.2f}, rel_d_nu_cal={rel_d_nu_cal:.3f}, ratio_sc_cal={ratio_sc_cal:.2f})",
                    epoch_i=epoch_i, path=metrics_csv_path,
                    te_mae_cal=row.get('te_mae_cal', float('nan')),
                    d_nu_cal=row.get('d_nu_cal', float('nan')),
                    rel_d_nu_cal=row.get('rel_d_nu_cal', float('nan')),
                    ratio_sc_cal=row.get('ratio_sc_cal', float('nan'))))

    return row


def plot_from_dataframes(res_train, res_test, std_reg, apply_cm, spect_set,
                         out_file_z, out_file_stats, title_label="", loss_type="nolog"):
    """
    Build and save Z-score and statistics (Sigma, C_m) figures directly from DataFrames
    without requiring model checkpoint files (.state / .model).
    """
    z_train, sig_train, cm_train, n_atoms_tr, n_mols_tr, std_reg_real = process_predictions(
        res_train, std_reg, apply_cm, spect_set, loss_type=loss_type
    )
    z_test, sig_test, cm_test, n_atoms_te, n_mols_te, _unused_std_reg = process_predictions(
        res_test, std_reg, apply_cm, spect_set, loss_type=loss_type
    )

    if len(z_train) < 2 or len(z_test) < 2:
        print(_("  [Plot] Skipping plot save {path}: insufficient valid data (possible NaN).", path=out_file_z))
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_file_z)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_file_stats)), exist_ok=True)

    fig_z, axes_z = plt.subplots(2, 2, figsize=(14, 10))
    analyze_and_plot_z(z_train, "Train", axes_z[:, 0], n_atoms_tr, n_mols_tr, title_label)
    analyze_and_plot_z(z_test, "Test", axes_z[:, 1], n_atoms_te, n_mols_te, title_label)
    plt.tight_layout()
    fig_z.savefig(out_file_z, dpi=300)
    plt.close(fig_z)
    print(_("Z-score plots saved to: '{path}'", path=out_file_z))

    fig_s, axes_s = plt.subplots(2, 2, figsize=(14, 10))
    plot_stats(sig_train, cm_train, "Train", axes_s[:, 0], std_reg_real, title_label)
    plot_stats(sig_test, cm_test, "Test", axes_s[:, 1], std_reg_real, title_label)
    plt.tight_layout()
    fig_s.savefig(out_file_stats, dpi=300)
    plt.close(fig_s)
    print(_("Statistics plots saved to: '{path}'", path=out_file_stats))


def save_csv_and_plot_epoch(net, dl_train_eval, dl_test_eval, tgt_nucs,
                            checkpoint_prefix, epoch_i, std_reg, protocol,
                            spect_set, plots_dir=None, use_cuda=True,
                            test_res=None, cm_norm="L2", lambda_penalty=0.0,
                            loss_type="nolog", beta=0.0, save_artifacts=True,
                            epoch_label=None, append_metrics=True,
                            git_commit=""):
    """
    Called on evaluation epochs (or for the final '.best' model):
    1) Evaluates train and test predictions in memory (reusing test_res if provided);
    2) When append_metrics=True, appends a summary row of metrics and Student-t parameters
       to <checkpoint_prefix>_metrics.csv;
    3) When save_artifacts=True, saves prediction CSV files (*_preds_train.csv, *_preds_test.csv)
       and generates Z-score and Sigma / C_m distribution plots.
    Returns the computed metrics dictionary (metrics_row) for use in EarlyStopping.
    """
    epoch_str = str(epoch_label) if epoch_label is not None else f"{epoch_i:08d}"
    base_with_epoch = f"{checkpoint_prefix}.{epoch_str}"
    if epoch_label is not None:
        csv_train_path = f"{checkpoint_prefix}.{epoch_str}_preds_train.csv"
        csv_test_path = f"{checkpoint_prefix}.{epoch_str}_preds_test.csv"
    else:
        csv_train_path = f"{base_with_epoch}_preds_train.csv"
        csv_test_path = f"{base_with_epoch}_preds_test.csv"
    metrics_csv_path = f"{checkpoint_prefix}_metrics.csv" if append_metrics else None

    net.eval()
    with torch.no_grad():
        train_eval_res = graph_conv_many_nuc_util.run_epoch(
            net, None, None, dl_train_eval,
            pred_only=True, USE_CUDA=use_cuda,
            return_pred=True, desc=f'csv_train (ep {epoch_i})',
            progress_bar=False
        )
        if test_res is not None and 'pred_mu' in test_res:
            test_eval_res = test_res
        else:
            test_eval_res = graph_conv_many_nuc_util.run_epoch(
                net, None, None, dl_test_eval,
                pred_only=True, USE_CUDA=use_cuda,
                return_pred=True, desc=f'csv_test (ep {epoch_i})',
                progress_bar=False
            )

    res_train_df = epoch_res_to_df(train_eval_res, tgt_nucs)
    res_test_df = epoch_res_to_df(test_eval_res, tgt_nucs)

    if save_artifacts:
        os.makedirs(os.path.dirname(os.path.abspath(csv_train_path)), exist_ok=True)
        res_train_df.to_csv(csv_train_path, index=False)
        res_test_df.to_csv(csv_test_path, index=False)
        print(_("  [Plot/CSV Ep {epoch_i:04d}] Saved CSVs: {train_path}, {test_path}",
                epoch_i=epoch_i, train_path=csv_train_path, test_path=csv_test_path))

    metrics_row = compute_and_append_epoch_metrics(
        res_train_df, res_test_df,
        epoch_i=epoch_i,
        std_reg=std_reg,
        protocol=protocol,
        spect_set=spect_set,
        cm_norm=cm_norm,
        lambda_penalty=lambda_penalty,
        metrics_csv_path=metrics_csv_path,
        loss_type=loss_type,
        beta=beta,
        git_commit=git_commit,
    )

    if save_artifacts:
        if plots_dir is None:
            plots_dir = f"plots_{spect_set}"
        else:
            plots_dir = plots_dir.replace("{NUC}", spect_set)
        os.makedirs(plots_dir, exist_ok=True)

        stage_model_name = os.path.basename(checkpoint_prefix)
        out_file_z = os.path.join(plots_dir, f"{stage_model_name}.zscore.{epoch_str}.png")
        out_file_stats = os.path.join(plots_dir, f"{stage_model_name}.stats.{epoch_str}.png")

        apply_cm = (protocol == "molcalib")
        plot_from_dataframes(
            res_train_df, res_test_df,
            std_reg=std_reg, apply_cm=apply_cm, spect_set=spect_set,
            out_file_z=out_file_z, out_file_stats=out_file_stats,
            title_label=f"{stage_model_name}.{epoch_str}",
            loss_type=loss_type
        )

    return metrics_row


def find_meta_file(input_path, explicit_meta=""):
    if explicit_meta and os.path.exists(explicit_meta):
        return explicit_meta

    base_name = input_path
    for suffix in ['_preds_train.csv', '_preds_test.csv', '.best.state', '.state', '.model', '.best.model', '.csv']:
        if base_name.endswith(suffix):
            base_name = base_name[:-len(suffix)]
            break
    else:
        base_name = os.path.splitext(input_path)[0]

    base_no_epoch = re.sub(r'\.\d{8}$', '', base_name)

    for cand in [base_no_epoch + ".meta", base_no_epoch + ".json", base_name + ".meta", base_name + ".json"]:
        if os.path.exists(cand):
            return cand
    return None


def resolve_csv_pair(input_path):
    """
    Given a path to one of the prediction CSVs or a checkpoint prefix,
    resolve the corresponding (csv_train, csv_test) pair.
    """
    if input_path.endswith('_preds_train.csv'):
        return input_path, input_path[:-len('_preds_train.csv')] + '_preds_test.csv'
    if input_path.endswith('_preds_test.csv'):
        return input_path[:-len('_preds_test.csv')] + '_preds_train.csv', input_path

    base = input_path
    for ext in ['.best.state', '.state', '.model', '.best.model']:
        if base.endswith(ext):
            base = base[:-len(ext)]
            break

    cand_train = base + '_preds_train.csv'
    cand_test = base + '_preds_test.csv'
    return cand_train, cand_test


def load_model_for_eval(state_path, meta):
    """
    Load a model from a .state (state_dict) or .model (serialized module) file.
    """
    obj = torch.load(state_path, map_location='cpu', weights_only=False)
    if isinstance(obj, torch.nn.DataParallel):
        net = obj.module
    elif isinstance(obj, torch.nn.Module):
        net = obj
    elif isinstance(obj, dict):
        state_dict = obj.get('state_dict', obj)
        cleaned_state_dict = {}
        for k, v in state_dict.items():
            clean_k = k[len("module."):] if k.startswith("module.") else k
            cleaned_state_dict[clean_k] = v

        net_params = meta['net_params'].copy()
        if meta.get('net_name') == 'NMRResPredictV2':
            net = nets.NMRResPredictV2(**net_params)
        else:
            net = nets.GraphVertModel(**net_params)
        net.load_state_dict(cleaned_state_dict, strict=True)
    else:
        raise ValueError(_("Unknown object type in {path}: {obj_type}", path=state_path, obj_type=type(obj)))

    if torch.cuda.is_available():
        net = net.cuda()
    net.eval()
    return net


def run_standalone_plot(state_or_csv_path, meta_path="", infile_override="",
                        protocol_override="", std_reg_override=None,
                        out_dir_template="plots_{NUC}", force_recalc=False,
                        loss_type_override=""):
    meta_file = find_meta_file(state_or_csv_path, meta_path)
    meta = None
    if meta_file is not None:
        print(_("Loading metadata: {path}", path=meta_file))
        if meta_file.endswith('.json'):
            meta = json.load(open(meta_file, 'r'))
        else:
            meta = pickle.load(open(meta_file, 'rb'))

    if meta is not None:
        tgt_nucs = meta.get('tgt_nucs', ['13C'])
        spect_set = tgt_nucs[0]
        std_reg = meta.get('loss_params', {}).get('std_regularize', 0.01 if spect_set == '1H' else 0.1)
        stage = meta.get('stage', '')
        meta_loss_type = meta.get('loss_params', {}).get('loss_type', '')
    else:
        spect_set = '1H' if '1H' in state_or_csv_path else '13C'
        tgt_nucs = [spect_set]
        std_reg = 0.01 if spect_set == '1H' else 0.1
        stage = ''
        meta_loss_type = ''

    if loss_type_override:
        loss_type = loss_type_override
    elif meta_loss_type in ['beta_nll', 'nolog']:
        loss_type = meta_loss_type
    elif 'betanll' in state_or_csv_path:
        loss_type = 'beta_nll'
    else:
        loss_type = 'nolog'

    if std_reg_override is not None:
        std_reg = std_reg_override

    if protocol_override:
        protocol = protocol_override
    elif stage in ['warmup', 'molcalib']:
        protocol = stage
    elif 'molcalib' in state_or_csv_path:
        protocol = 'molcalib'
    else:
        protocol = 'warmup'

    apply_cm = (protocol == 'molcalib')
    apply_str = _("YES") if apply_cm else _("NO")
    print(_("Nucleus: {spect_set} | Loss: {loss_type} | Protocol: {protocol} (subtract C_m={apply_str}) | std_reg={std_reg}",
            spect_set=spect_set, loss_type=loss_type, protocol=protocol, apply_str=apply_str, std_reg=std_reg))

    csv_train_path, csv_test_path = resolve_csv_pair(state_or_csv_path)

    if os.path.exists(csv_train_path) and os.path.exists(csv_test_path) and not force_recalc:
        print(_("Found existing prediction CSV files (model evaluation not required):"))
        print(f"  Train CSV: {csv_train_path}")
        print(f"  Test  CSV: {csv_test_path}")
        res_train = pd.read_csv(csv_train_path)
        res_test = pd.read_csv(csv_test_path)
    else:
        if not os.path.exists(state_or_csv_path):
            raise FileNotFoundError(
                _("Neither prediction CSV files ({csv_path}) nor model weights file ({state_path}) were found.",
                  csv_path=csv_train_path, state_path=state_or_csv_path)
            )
        if meta is None:
            raise FileNotFoundError(
                _("A .meta or .json file is required to compute predictions from model weights ({state_path}).",
                  state_path=state_or_csv_path)
            )

        infile = infile_override if infile_override else meta['infile']
        if not os.path.exists(infile):
            local_infile = os.path.join("graph_conv_many_nuc_pipeline.datasets", os.path.basename(infile))
            if os.path.exists(local_infile):
                infile = local_infile
            else:
                raise FileNotFoundError(_("Dataset file not found: {path}", path=infile))

        print(_("Reading source dataset: {path}", path=infile))
        dataset_hparams = meta['dataset_hparams']
        is_v2 = (meta.get('net_name') == 'NMRResPredictV2')
        ch2_perm_inv = bool(meta.get('loss_params', {}).get('ch2_perm_invariant', False))
        ds_train, ds_test = graph_conv_many_nuc_util.make_datasets(
            {'filename': infile}, dataset_hparams, min_atoms=5,
            return_idx=is_v2, return_ch2_pairs=ch2_perm_inv
        )
        dl_train_eval = torch.utils.data.DataLoader(ds_train, batch_size=64, shuffle=False, num_workers=4)
        dl_test_eval = torch.utils.data.DataLoader(ds_test, batch_size=64, shuffle=False, num_workers=4)

        print(_("Initializing model from checkpoint: {path}", path=state_or_csv_path))
        net = load_model_for_eval(state_or_csv_path, meta)
        use_cuda = torch.cuda.is_available()

        with torch.no_grad():
            print(_("Computing predictions for training set..."))
            train_eval_res = graph_conv_many_nuc_util.run_epoch(
                net, None, None, dl_train_eval,
                pred_only=True, USE_CUDA=use_cuda,
                return_pred=True, desc='predict_train',
                progress_bar=True
            )
            print(_("Computing predictions for test set..."))
            test_eval_res = graph_conv_many_nuc_util.run_epoch(
                net, None, None, dl_test_eval,
                pred_only=True, USE_CUDA=use_cuda,
                return_pred=True, desc='predict_test',
                progress_bar=True
            )

        res_train = epoch_res_to_df(train_eval_res, tgt_nucs)
        res_test = epoch_res_to_df(test_eval_res, tgt_nucs)

        print(_("Saving results to {train_path} and {test_path}...",
                train_path=csv_train_path, test_path=csv_test_path))
        res_train.to_csv(csv_train_path, index=False)
        res_test.to_csv(csv_test_path, index=False)

    out_dir = out_dir_template.replace("{NUC}", spect_set)
    os.makedirs(out_dir, exist_ok=True)

    state_basename = os.path.basename(state_or_csv_path)
    clean_base = state_basename
    for suffix in ['_preds_train.csv', '_preds_test.csv', '.state', '.model', '.csv']:
        if clean_base.endswith(suffix):
            clean_base = clean_base[:-len(suffix)]
            break

    parts = clean_base.split('.')
    if len(parts) >= 2 and (parts[-1].isdigit() or parts[-1] == 'best'):
        epoch_tag = parts[-1]
        prefix = ".".join(parts[:-1])
        out_file_z = os.path.join(out_dir, f"{prefix}.zscore.{epoch_tag}.png")
        out_file_stats = os.path.join(out_dir, f"{prefix}.stats.{epoch_tag}.png")
    else:
        out_file_z = os.path.join(out_dir, f"{clean_base}.zscore.png")
        out_file_stats = os.path.join(out_dir, f"{clean_base}.stats.png")

    plot_from_dataframes(
        res_train, res_test,
        std_reg=std_reg, apply_cm=apply_cm, spect_set=spect_set,
        out_file_z=out_file_z, out_file_stats=out_file_stats,
        title_label=state_basename,
        loss_type=loss_type
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=_("Plot Z-score and Sigma/C_m distributions from a checkpoint or prediction CSV")
    )
    parser.add_argument("--state", type=str, required=True,
                        help=_("Path to model file (.state/.model) OR prediction CSV file (*_preds_train.csv)"))
    parser.add_argument("--meta", type=str, default="",
                        help=_("Path to .meta or .json file (optional, auto-detected if omitted)"))
    parser.add_argument("--infile", type=str, default="",
                        help=_("Path to .pickle dataset file (required only when prediction CSVs are absent)"))
    parser.add_argument("--protocol", type=str, choices=["warmup", "molcalib"], default="",
                        help=_("Explicit protocol override (if omitted, inferred from metadata or filename)"))
    parser.add_argument("--loss_type", type=str, choices=["beta_nll", "nolog"], default="",
                        help=_("Explicit loss type override (if omitted, inferred from metadata or filename)"))
    parser.add_argument("--min_error", type=float, default=None,
                        help=_("Explicit std_regularize override (defaults to value in metadata)"))
    parser.add_argument("--out_dir", type=str, default="plots_{NUC}",
                        help=_("Output directory for plots (default: plots_13C or plots_1H)"))
    parser.add_argument("--force_recalc", action="store_true",
                        help=_("Force recomputation of predictions from the model even if CSVs exist"))
    args = parser.parse_args()
    run_provenance.print_run_provenance(run_provenance.collect_run_provenance(cli_args=args))

    run_standalone_plot(
        state_or_csv_path=args.state,
        meta_path=args.meta,
        infile_override=args.infile,
        protocol_override=args.protocol,
        std_reg_override=args.min_error,
        out_dir_template=args.out_dir,
        force_recalc=args.force_recalc,
        loss_type_override=args.loss_type
    )
