"""
Statistical significance analysis of per-molecule NMR shift offsets C_m != 0.

Supports the same CLI interface as plot_z_score.py (--state, --meta, --infile,
--protocol, --loss_type, --min_error, --out_dir, --force_recalc) plus --alpha.

For each molecule m with N_m >= 2 atoms, residuals delta_i = y_i - mu_i, and
predicted per-atom uncertainties sigma_i (weights w_i = 1 / sigma_i^2):
  1) Inverse-variance weighted offset:
         C_m = sum(w_i * delta_i) / sum(w_i)
  2) A priori standard error from known sigma_i:
         SE_prior(C_m) = 1 / sqrt(sum(w_i))
  3) Empirical degrees-of-freedom-corrected standard error (Birge factor, df = N_m - 1):
         chi2_red = sum(w_i * (delta_i - C_m)^2) / (N_m - 1)
         SE_emp(C_m) = SE_prior(C_m) * sqrt(chi2_red)
  4) Two-sided Student-t test for H0: C_m = 0:
         t_m = C_m / SE_emp(C_m) ~ t_{df = N_m - 1}
         p_t = 2 * P(T_{df} >= |t_m|)
"""

import argparse
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch

import graph_conv_many_nuc_util
import plot_z_score
import run_provenance


def compute_cm_table(df, spect_set="13C", std_reg=0.1, loss_type="beta_nll"):
    df = df.copy()
    if loss_type == "beta_nll":
        std_real = df["pred_std"].astype(np.float64)
    else:
        mu_scale, std_scale = (0.05, 10.0) if spect_set == "1H" else (1.0, 1.0)
        std_real = (df["pred_std"].astype(np.float64) + float(std_reg)) * (mu_scale / std_scale)

    std_real = np.maximum(std_real, 1e-8)
    y_aligned = plot_z_score.align_ch2_df_values(df, std_real.values, apply_cm=True)
    df["delta"] = y_aligned - df["pred_mu"].astype(np.float64)
    df["sigma"] = std_real
    df["w"] = 1.0 / (df["sigma"] ** 2)
    df["wd"] = df["w"] * df["delta"]

    g = df.groupby("m_pos")
    sum_w = g["w"].sum()
    cm = g["wd"].sum() / sum_w
    n_m = g["delta"].count()

    df["cm"] = df["m_pos"].map(cm)
    df["w_res2"] = df["w"] * ((df["delta"] - df["cm"]) ** 2)
    rss_w = df.groupby("m_pos")["w_res2"].sum()

    m = pd.DataFrame({
        "m_pos": cm.index,
        "n_atoms": n_m.values,
        "cm": cm.values,
        "sum_w": sum_w.values,
        "rss_w": rss_w.values,
    })
    m["se_prior"] = 1.0 / np.sqrt(m["sum_w"])
    m["df"] = np.maximum(m["n_atoms"] - 1, 0)

    # Empirical Birge-corrected SE and Student-t test (for n_atoms >= 2)
    m["chi2_red"] = np.where(m["df"] > 0, m["rss_w"] / np.maximum(m["df"], 1), np.nan)
    m["se_emp"] = np.where(m["df"] > 0, m["se_prior"] * np.sqrt(np.maximum(m["chi2_red"], 1e-12)), m["se_prior"])
    m["t_stat"] = m["cm"] / np.maximum(m["se_emp"], 1e-12)
    m["p_t"] = np.where(
        m["df"] > 0,
        2.0 * stats.t.sf(np.abs(m["t_stat"]), df=np.maximum(m["df"], 1)),
        2.0 * stats.norm.sf(np.abs(m["cm"] / m["se_prior"])),
    )

    m["z_prior"] = m["cm"] / m["se_prior"]
    m["p_z"] = 2.0 * stats.norm.sf(np.abs(m["z_prior"]))
    return m


def plot_cm_analysis(m_train, m_test, nucleus, out_file_se, out_file_split, alpha=0.05):
    os.makedirs(os.path.dirname(os.path.abspath(out_file_se)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_file_split)), exist_ok=True)

    # 1. Distribution of SE(C_m): empirical df-corrected vs a priori
    fig1, axes1 = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (split_name, m) in zip(axes1, [("Train", m_train), ("Test", m_test)]):
        se_emp = m["se_emp"].dropna().values
        se_pri = m["se_prior"].dropna().values
        hi = float(np.percentile(np.concatenate([se_emp, se_pri]), 99))
        bins = np.linspace(0.0, hi, 60)

        ax.hist(se_pri[se_pri <= hi], bins=bins, density=True, alpha=0.45, color="gray",
                label=f"SE_prior (mean={se_pri.mean():.3f}, med={np.median(se_pri):.3f})")
        ax.hist(se_emp[se_emp <= hi], bins=bins, density=True, alpha=0.65, color="teal",
                label=f"SE_emp df=N-1 (mean={se_emp.mean():.3f}, med={np.median(se_emp):.3f})")
        ax.axvline(se_emp.mean(), color="darkred", linestyle="--", linewidth=1.5)
        ax.set_title(f"{nucleus} ({split_name}, {len(m)} mols): Распределение ошибок SE(C_m)")
        ax.set_xlabel("Ошибка оценки C_m (SE) [ppm]")
        ax.set_ylabel("Плотность вероятности")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    plt.tight_layout()
    fig1.savefig(out_file_se, dpi=300)
    plt.close(fig1)

    # 2. C_m distribution split into significant (p < alpha) vs indistinguishable from 0 (p >= alpha)
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (split_name, m) in zip(axes2, [("Train", m_train), ("Test", m_test)]):
        sig_mask = m["p_t"] < alpha
        cm_sig = m.loc[sig_mask, "cm"].values
        cm_ns = m.loc[~sig_mask, "cm"].values
        pct_sig = 100.0 * sig_mask.mean()
        pct_ns = 100.0 - pct_sig

        all_cm = m["cm"].values
        q_lo, q_hi = np.percentile(all_cm, [1, 99])
        bins = np.linspace(q_lo, q_hi, 65)

        ax.hist(cm_ns[(cm_ns >= q_lo) & (cm_ns <= q_hi)], bins=bins, alpha=0.65, color="steelblue",
                label=f"Неотличимы от 0 (p >= {alpha}): {len(cm_ns)} ({pct_ns:.1f}%)")
        ax.hist(cm_sig[(cm_sig >= q_lo) & (cm_sig <= q_hi)], bins=bins, alpha=0.70, color="crimson",
                label=f"Значимо C_m != 0 (p < {alpha}): {len(cm_sig)} ({pct_sig:.1f}%)")
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.3)
        ax.set_title(f"{nucleus} ({split_name}, {len(m)} mols): Значимые vs Незначимые C_m")
        ax.set_xlabel("Сдвиг молекулы C_m [ppm] [1-99 перцентиль]")
        ax.set_ylabel("Частота (молекулы)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    plt.tight_layout()
    fig2.savefig(out_file_split, dpi=300)
    plt.close(fig2)


def run_cm_analysis(state_or_csv_path, meta_path="", infile_override="",
                    protocol_override="", std_reg_override=None,
                    out_dir_template="plots_{NUC}", force_recalc=False,
                    loss_type_override="", alpha=0.05):
    meta_file = plot_z_score.find_meta_file(state_or_csv_path, meta_path)
    meta = None
    if meta_file is not None:
        print(f"Loading metadata: {meta_file}")
        if meta_file.endswith(".json"):
            with open(meta_file, "r") as f:
                meta = json.load(f)
        else:
            with open(meta_file, "rb") as f:
                meta = pickle.load(f)

    if meta is not None:
        tgt_nucs = meta.get("tgt_nucs", ["13C"])
        spect_set = tgt_nucs[0]
        std_reg = meta.get("loss_params", {}).get("std_regularize", 0.01 if spect_set == "1H" else 0.1)
        stage = meta.get("stage", "")
        meta_loss_type = meta.get("loss_params", {}).get("loss_type", "")
    else:
        spect_set = "1H" if "1H" in state_or_csv_path else "13C"
        tgt_nucs = [spect_set]
        std_reg = 0.01 if spect_set == "1H" else 0.1
        stage = ""
        meta_loss_type = ""

    if loss_type_override:
        loss_type = loss_type_override
    elif meta_loss_type in ["beta_nll", "nolog"]:
        loss_type = meta_loss_type
    elif "betanll" in state_or_csv_path:
        loss_type = "beta_nll"
    else:
        loss_type = "nolog"

    if std_reg_override is not None:
        std_reg = std_reg_override

    if protocol_override:
        protocol = protocol_override
    elif stage in ["warmup", "molcalib"]:
        protocol = stage
    elif "molcalib" in state_or_csv_path:
        protocol = "molcalib"
    else:
        protocol = "warmup"

    print(f"Nucleus: {spect_set} | Loss: {loss_type} | Protocol: {protocol} | std_reg={std_reg} | alpha={alpha}")

    csv_train_path, csv_test_path = plot_z_score.resolve_csv_pair(state_or_csv_path)
    # Also check '.best_preds_*.csv' generated automatically at end of training
    if (not os.path.exists(csv_train_path) or not os.path.exists(csv_test_path)) and (
        state_or_csv_path.endswith(".best.state") or state_or_csv_path.endswith(".best.model")
    ):
        best_base = state_or_csv_path[:-len(".state")] if state_or_csv_path.endswith(".state") else state_or_csv_path[:-len(".model")]
        alt_tr = best_base + "_preds_train.csv"
        alt_te = best_base + "_preds_test.csv"
        if os.path.exists(alt_tr) and os.path.exists(alt_te):
            csv_train_path, csv_test_path = alt_tr, alt_te

    if os.path.exists(csv_train_path) and os.path.exists(csv_test_path) and not force_recalc:
        print("Found existing prediction CSV files:")
        print(f"  Train CSV: {csv_train_path}")
        print(f"  Test  CSV: {csv_test_path}")
        res_train = pd.read_csv(csv_train_path)
        res_test = pd.read_csv(csv_test_path)
    else:
        if not os.path.exists(state_or_csv_path):
            raise FileNotFoundError(
                f"Neither prediction CSVs ({csv_train_path}) nor checkpoint ({state_or_csv_path}) were found."
            )
        if meta is None:
            raise FileNotFoundError(
                f"A .meta or .json file is required to compute predictions from weights ({state_or_csv_path})."
            )

        infile = infile_override if infile_override else meta["infile"]
        if not os.path.exists(infile):
            local_infile = os.path.join("graph_conv_many_nuc_pipeline.datasets", os.path.basename(infile))
            if os.path.exists(local_infile):
                infile = local_infile
            else:
                raise FileNotFoundError(f"Dataset file not found: {infile}")

        print(f"Reading source dataset: {infile}")
        is_v2 = (meta.get("net_name") == "NMRResPredictV2")
        ch2_perm_inv = bool(meta.get("loss_params", {}).get("ch2_perm_invariant", False))
        ds_train, ds_test = graph_conv_many_nuc_util.make_datasets(
            {"filename": infile}, meta["dataset_hparams"], min_atoms=5,
            return_idx=is_v2, return_ch2_pairs=ch2_perm_inv
        )
        dl_train_eval = torch.utils.data.DataLoader(ds_train, batch_size=64, shuffle=False, num_workers=4)
        dl_test_eval = torch.utils.data.DataLoader(ds_test, batch_size=64, shuffle=False, num_workers=4)

        print(f"Initializing model from checkpoint: {state_or_csv_path}")
        net = plot_z_score.load_model_for_eval(state_or_csv_path, meta)
        use_cuda = torch.cuda.is_available()

        with torch.no_grad():
            train_eval_res = graph_conv_many_nuc_util.run_epoch(
                net, None, None, dl_train_eval,
                pred_only=True, USE_CUDA=use_cuda, return_pred=True, desc="predict_train", progress_bar=True
            )
            test_eval_res = graph_conv_many_nuc_util.run_epoch(
                net, None, None, dl_test_eval,
                pred_only=True, USE_CUDA=use_cuda, return_pred=True, desc="predict_test", progress_bar=True
            )

        res_train = plot_z_score.epoch_res_to_df(train_eval_res, tgt_nucs)
        res_test = plot_z_score.epoch_res_to_df(test_eval_res, tgt_nucs)
        res_train.to_csv(csv_train_path, index=False)
        res_test.to_csv(csv_test_path, index=False)
        print(f"Saved prediction CSVs: {csv_train_path}, {csv_test_path}")

    m_tr = compute_cm_table(res_train, spect_set=spect_set, std_reg=std_reg, loss_type=loss_type)
    m_te = compute_cm_table(res_test, spect_set=spect_set, std_reg=std_reg, loss_type=loss_type)

    base_out = state_or_csv_path
    for suffix in ["_preds_train.csv", "_preds_test.csv", ".best.state", ".best.model", ".state", ".model", ".csv"]:
        if base_out.endswith(suffix):
            base_out = base_out[:-len(suffix)]
            break

    sig_tr_csv = f"{base_out}_cm_significance_train.csv"
    sig_te_csv = f"{base_out}_cm_significance_test.csv"
    m_tr.to_csv(sig_tr_csv, index=False, float_format="%.6f")
    m_te.to_csv(sig_te_csv, index=False, float_format="%.6f")

    out_dir = out_dir_template.replace("{NUC}", spect_set)
    os.makedirs(out_dir, exist_ok=True)

    state_basename = os.path.basename(state_or_csv_path)
    clean_base = state_basename
    for suffix in ["_preds_train.csv", "_preds_test.csv", ".state", ".model", ".csv"]:
        if clean_base.endswith(suffix):
            clean_base = clean_base[:-len(suffix)]
            break

    parts = clean_base.split(".")
    if len(parts) >= 2 and (parts[-1].isdigit() or parts[-1] == "best"):
        epoch_tag = parts[-1]
        prefix = ".".join(parts[:-1])
        out_file_se = os.path.join(out_dir, f"{prefix}.cm_se.{epoch_tag}.png")
        out_file_split = os.path.join(out_dir, f"{prefix}.cm_sig_split.{epoch_tag}.png")
    else:
        out_file_se = os.path.join(out_dir, f"{clean_base}.cm_se.png")
        out_file_split = os.path.join(out_dir, f"{clean_base}.cm_sig_split.png")

    plot_cm_analysis(m_tr, m_te, spect_set, out_file_se, out_file_split, alpha=alpha)

    for split_name, m in [("Train", m_tr), ("Test", m_te)]:
        sig_t = (m["p_t"] < alpha).mean() * 100.0
        ns_t = 100.0 - sig_t
        sig_z = (m["p_z"] < alpha).mean() * 100.0
        print(
            f"[{spect_set} {split_name}] mols={len(m)}, df(med)={int(m['df'].median())} | "
            f"cm: mean={m['cm'].mean():.4f}, std={m['cm'].std():.4f} | "
            f"SE_emp: mean={m['se_emp'].mean():.4f}, med={m['se_emp'].median():.4f} | "
            f"SE_prior: mean={m['se_prior'].mean():.4f} | "
            f"t-test(df=N-1): p<{alpha}={sig_t:.2f}%, p>={alpha}={ns_t:.2f}% | "
            f"z_prior(p<{alpha})={sig_z:.2f}%"
        )
    print(f"Saved significance CSVs: {sig_tr_csv}, {sig_te_csv}")
    print(f"Saved plots: {out_file_se}, {out_file_split}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze statistical significance of per-molecule C_m != 0 from a checkpoint or prediction CSV"
    )
    parser.add_argument("--state", type=str, required=True,
                        help="Path to model file (.state/.model) OR prediction CSV file (*_preds_train.csv)")
    parser.add_argument("--meta", type=str, default="",
                        help="Path to .meta or .json file (optional, auto-detected if omitted)")
    parser.add_argument("--infile", type=str, default="",
                        help="Path to .pickle dataset file (required only when prediction CSVs are absent)")
    parser.add_argument("--protocol", type=str, choices=["warmup", "molcalib"], default="",
                        help="Explicit protocol override (if omitted, inferred from metadata or filename)")
    parser.add_argument("--loss_type", type=str, choices=["beta_nll", "nolog"], default="",
                        help="Explicit loss type override (if omitted, inferred from metadata or filename)")
    parser.add_argument("--min_error", type=float, default=None,
                        help="Explicit std_regularize override (defaults to value in metadata)")
    parser.add_argument("--out_dir", type=str, default="plots_{NUC}",
                        help="Output directory for plots (default: plots_13C or plots_1H)")
    parser.add_argument("--force_recalc", action="store_true",
                        help="Force recomputation of predictions from the model even if CSVs exist")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Significance level alpha (default: 0.05)")
    args = parser.parse_args()
    run_provenance.print_run_provenance(run_provenance.collect_run_provenance(cli_args=args))

    run_cm_analysis(
        state_or_csv_path=args.state,
        meta_path=args.meta,
        infile_override=args.infile,
        protocol_override=args.protocol,
        std_reg_override=args.min_error,
        out_dir_template=args.out_dir,
        force_recalc=args.force_recalc,
        loss_type_override=args.loss_type,
        alpha=args.alpha,
    )
