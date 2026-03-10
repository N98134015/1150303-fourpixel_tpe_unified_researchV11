#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _require_cols(df: pd.DataFrame, cols: list[str], name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"[{name}] missing columns: {missing}")


def fig_comprehensive_4px_proof(sec: pd.DataFrame, run: pd.DataFrame, ks: pd.DataFrame, outpath: Path):
    """
    Reproduce a 'comprehensive' figure from mean tables:
    (A) Entropy distribution by spe_mode
    (B) Cost-benefit scatter: encrypt_ms vs entropy (color by spe_mode)
    (C) Minimum entropy by spe_mode
    (D) NPCR distribution by spe_mode
    (E) Mean encrypt_ms by block_size (grouped by spe_mode)
    """
    _require_cols(sec, ["spe_mode", "Entropy"], "security_mean")
    _require_cols(run, ["spe_mode", "block_size", "encrypt_ms"], "runtime_mean")
    _require_cols(ks,  ["spe_mode", "keysens_npcr"], "keysens_mean")

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.1])

    # (A) Entropy Distribution
    axA = fig.add_subplot(gs[0, 0])
    groups = [sec.loc[sec["spe_mode"] == m, "Entropy"].values for m in ["3px", "4px"] if m in sec["spe_mode"].unique()]
    labels = [m for m in ["3px", "4px"] if m in sec["spe_mode"].unique()]
    axA.boxplot(groups, labels=labels, showfliers=False)
    axA.set_title("(A) Entropy Distribution (Fixed Scale)")
    axA.set_xlabel("spe_mode")
    axA.set_ylabel("Entropy")
    axA.set_ylim(7.3, 7.8)

    # (B) Cost-Benefit scatter
    axB = fig.add_subplot(gs[0, 1])
    # Join entropy onto runtime rows by the common design factors if possible; fallback to spe_mode-level mean.
    run2 = run.copy()
    ent_by_mode = sec.groupby("spe_mode")["Entropy"].mean()
    run2["Entropy_proxy"] = run2["spe_mode"].map(ent_by_mode)
    for m, marker in [("3px", "o"), ("4px", "x")]:
        sub = run2[run2["spe_mode"] == m]
        if len(sub) == 0:
            continue
        axB.scatter(sub["encrypt_ms"], sub["Entropy_proxy"], marker=marker, label=m, alpha=0.85)
    axB.set_title("(B) Cost-Benefit Analysis: Encryption Time vs Security")
    axB.set_xlabel("Encryption Time (ms) - Left is Faster")
    axB.set_ylabel("Entropy - Higher is Better")
    axB.legend()

    # (C) Minimum observed entropy
    axC = fig.add_subplot(gs[1, 0])
    min_ent = sec.groupby("spe_mode")["Entropy"].min().reindex(["3px", "4px"])
    axC.bar(min_ent.index, min_ent.values)
    axC.set_title('(C) The "Weakest Link": Minimum Observed Entropy')
    axC.set_xlabel("spe_mode")
    axC.set_ylabel("Minimum Entropy (Higher Floor is Safer)")
    axC.set_ylim(7.2, 7.6)

    # (D) NPCR distribution
    axD = fig.add_subplot(gs[1, 1])
    data = [ks.loc[ks["spe_mode"] == m, "keysens_npcr"].values for m in ["3px", "4px"] if m in ks["spe_mode"].unique()]
    labels = [m for m in ["3px", "4px"] if m in ks["spe_mode"].unique()]
    parts = axD.violinplot(data, showmeans=True, showextrema=True)
    axD.set_xticks(np.arange(1, len(labels) + 1))
    axD.set_xticklabels(labels)
    axD.set_title("(D) Key Sensitivity Stability (NPCR Distribution)")
    axD.set_xlabel("spe_mode")
    axD.set_ylabel("keysens_npcr")
    # theoretical "ideal" line shown in your figure; keep as reference only
    axD.axhline(99.61, linestyle="--", linewidth=1, label="Theoretical Ideal (99.61%)")
    axD.legend(loc="lower right")

    # (E) Avg encryption time by block_size
    axE = fig.add_subplot(gs[2, :])
    pivot = run.groupby(["block_size", "spe_mode"])["encrypt_ms"].mean().unstack("spe_mode")
    x = np.arange(len(pivot.index))
    width = 0.35
    if "3px" in pivot.columns:
        axE.bar(x - width/2, pivot["3px"].values, width=width, label="3px")
    if "4px" in pivot.columns:
        axE.bar(x + width/2, pivot["4px"].values, width=width, label="4px")
    axE.set_xticks(x)
    axE.set_xticklabels(pivot.index.astype(str))
    axE.set_title("(E) Computational Cost: Average Encryption Time by Block Size")
    axE.set_xlabel("block_size")
    axE.set_ylabel("Time (ms)")
    axE.legend()

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def fig_multimedia_security_analysis(sec: pd.DataFrame, ks: pd.DataFrame, rob: pd.DataFrame, outpath: Path):
    """
    A 5-panel 'multimedia' figure:
    (A) Entropy stability by block_size within spe_mode
    (B) NPCR heatmap by key_kind x perm_kind
    (C) Robustness (PSNR) vs param for a chosen attack family
    (D) Trade-off scatter: Entropy vs Corr_H (color by spe_mode)
    (E) NPCR bar by key_kind (hue spe_mode) with simple std bars
    """
    _require_cols(sec, ["spe_mode", "block_size", "Entropy", "Corr_H"], "security_mean")
    _require_cols(ks,  ["spe_mode", "key_kind", "perm_kind", "keysens_npcr"], "keysens_mean")
    _require_cols(rob, ["spe_mode", "disturb", "param", "psnr"], "robustness_mean")

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])

    # (A) Entropy stability: boxplot for each block_size within each spe_mode
    axA = fig.add_subplot(gs[0, 0])
    # Make grouped boxplots: for each spe_mode, concatenate per block_size
    modes = [m for m in ["3px", "4px"] if m in sec["spe_mode"].unique()]
    blocks = sorted(sec["block_size"].unique())
    positions = []
    data = []
    labels = []
    pos = 1
    for m in modes:
        for b in blocks:
            vals = sec[(sec["spe_mode"] == m) & (sec["block_size"] == b)]["Entropy"].values
            if len(vals) == 0:
                continue
            data.append(vals)
            positions.append(pos)
            labels.append(f"{m}\n{b}")
            pos += 1
        pos += 1  # gap between modes
    axA.boxplot(data, positions=positions, showfliers=False)
    axA.set_xticks(positions)
    axA.set_xticklabels(labels, rotation=0)
    axA.set_title("(A) Entropy Stability Distribution: 3px vs 4px")
    axA.set_ylabel("Entropy")
    axA.axhline(8.0, linestyle="--", linewidth=1, label="Ideal (8.0)")
    axA.legend(loc="lower right")

    # (B) NPCR heatmap by key_kind x perm_kind (averaged over spe_mode & block_size implicitly by table)
    axB = fig.add_subplot(gs[0, 1])
    heat = ks.pivot_table(index="key_kind", columns="perm_kind", values="keysens_npcr", aggfunc="mean")
    im = axB.imshow(heat.values, aspect="auto")
    axB.set_xticks(np.arange(len(heat.columns)))
    axB.set_xticklabels(heat.columns)
    axB.set_yticks(np.arange(len(heat.index)))
    axB.set_yticklabels(heat.index)
    axB.set_title("(B) Key Sensitivity (NPCR) Heatmap")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            axB.text(j, i, f"{heat.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=axB, fraction=0.046, pad=0.04, label="NPCR (%)")

    # (C) Robustness: PSNR vs param for saltpepper (as a representative)
    axC = fig.add_subplot(gs[1, :])
    for m, marker in [("3px", "o"), ("4px", "x")]:
        sub = rob[(rob["spe_mode"] == m) & (rob["disturb"] == "saltpepper")].sort_values("param")
        if len(sub) == 0:
            continue
        axC.plot(sub["param"], sub["psnr"], marker=marker, label=m)
    axC.set_title("(C) Robustness Analysis: PSNR Degradation under Attacks (saltpepper)")
    axC.set_xlabel("Attack Intensity (param)")
    axC.set_ylabel("PSNR (dB)")
    axC.legend()

    # (D) Trade-off: Entropy vs Corr_H scatter
    axD = fig.add_subplot(gs[2, 0])
    for m, marker in [("3px", "o"), ("4px", "x")]:
        sub = sec[sec["spe_mode"] == m]
        if len(sub) == 0:
            continue
        axD.scatter(sub["Entropy"], sub["Corr_H"], marker=marker, label=m, alpha=0.85)
    axD.set_title("(D) Security Trade-off: Entropy vs Horizontal Correlation")
    axD.set_xlabel("Entropy (Higher is better)")
    axD.set_ylabel("Horizontal Correlation (Lower is better)")
    axD.legend()

    # (E) NPCR by key_kind with error bars
    axE = fig.add_subplot(gs[2, 1])
    grp = ks.groupby(["key_kind", "spe_mode"])["keysens_npcr"]
    mean = grp.mean().unstack("spe_mode")
    std = grp.std(ddof=1).unstack("spe_mode")
    x = np.arange(len(mean.index))
    width = 0.35
    if "3px" in mean.columns:
        axE.bar(x - width/2, mean["3px"].values, width=width, yerr=std["3px"].values, capsize=4, label="3px")
    if "4px" in mean.columns:
        axE.bar(x + width/2, mean["4px"].values, width=width, yerr=std["4px"].values, capsize=4, label="4px")
    axE.set_xticks(x)
    axE.set_xticklabels(mean.index)
    axE.set_title("(E) Overall Sensitivity (NPCR) by Key Algorithm")
    axE.set_xlabel("key_kind")
    axE.set_ylabel("keysens_npcr")
    axE.axhline(99.61, linestyle="--", linewidth=1)
    axE.legend()

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def fig_proof_of_4px_superiority(sec: pd.DataFrame, rob: pd.DataFrame, outpath: Path):
    """
    A 3-panel figure focusing on robustness & entropy:
    (A) saltpepper PSNR curve
    (B) entropy comparison (spe_mode)
    (C) PSNR drop from param min->max (saltpepper), grouped by spe_mode
    """
    _require_cols(sec, ["spe_mode", "Entropy"], "security_mean")
    _require_cols(rob, ["spe_mode", "disturb", "param", "psnr"], "robustness_mean")

    fig = plt.figure(figsize=(16, 7))
    gs = fig.add_gridspec(2, 2)

    # (A) saltpepper curve
    axA = fig.add_subplot(gs[0, :])
    for m, marker in [("3px", "o"), ("4px", "x")]:
        sub = rob[(rob["spe_mode"] == m) & (rob["disturb"] == "saltpepper")].sort_values("param")
        if len(sub) == 0:
            continue
        axA.plot(sub["param"], sub["psnr"], marker=marker, label=m)
    axA.set_title("(A) Robustness Decay Analysis: Salt & Pepper Noise")
    axA.set_xlabel("Noise Intensity (param)")
    axA.set_ylabel("PSNR (dB) - Higher is Better")
    axA.legend()

    # (B) entropy stability (simple)
    axB = fig.add_subplot(gs[1, 0])
    ent = sec.groupby("spe_mode")["Entropy"].agg(["mean", "min"])
    axB.bar(ent.index, ent["mean"].values, label="mean")
    axB.set_title("(B) Entropy Stability Comparison")
    axB.set_xlabel("spe_mode")
    axB.set_ylabel("Entropy")
    axB.axhline(8.0, linestyle="--", linewidth=1, label="Ideal (8.0)")
    axB.legend()

    # (C) PSNR drop from min param to max param (saltpepper)
    axC = fig.add_subplot(gs[1, 1])
    drops = []
    labels = []
    for m in ["3px", "4px"]:
        sub = rob[(rob["spe_mode"] == m) & (rob["disturb"] == "saltpepper")].sort_values("param")
        if len(sub) == 0:
            continue
        drop = sub["psnr"].iloc[0] - sub["psnr"].iloc[-1]
        drops.append(drop)
        labels.append(m)
    axC.bar(labels, drops)
    axC.set_title("(C) Performance Drop from Param(min) to Param(max)")
    axC.set_xlabel("spe_mode")
    axC.set_ylabel("PSNR Loss (dB) - Lower is Better")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--security", required=True, help="security_mean.csv path")
    ap.add_argument("--runtime", required=True, help="runtime_mean.csv path")
    ap.add_argument("--keysens", required=True, help="keysens_mean.csv path")
    ap.add_argument("--robustness", required=True, help="robustness_mean.csv path")
    ap.add_argument("--outdir", default=".", help="output directory")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    sec = pd.read_csv(args.security)
    run = pd.read_csv(args.runtime)
    ks  = pd.read_csv(args.keysens)
    rob = pd.read_csv(args.robustness)

    fig_comprehensive_4px_proof(sec, run, ks, outdir / "comprehensive_4px_proof.png")
    fig_multimedia_security_analysis(sec, ks, rob, outdir / "multimedia_security_analysis.png")
    fig_proof_of_4px_superiority(sec, rob, outdir / "proof_of_4px_superiority.png")

    print("Done. Generated:")
    print(" - comprehensive_4px_proof.png")
    print(" - multimedia_security_analysis.png")
    print(" - proof_of_4px_superiority.png")


if __name__ == "__main__":
    main()