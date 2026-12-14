#!/usr/bin/env python3
"""R15.1: generate the six main figures from committed artifacts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# IEEE PDF eXpress accepts Type 1 / TrueType only; Matplotlib's default Type 3
# fonts are rejected. 42 = embed TrueType (CID) subsets.
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.counterfactual_dataset import split_parameter_values
from causal_alignment.das import DASAligner, DASIntervention, capture_activation
from experiments.r11_das_pinn import (
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _train_dir,
)

BASE = ROOT / "runs" / "r14_replication"
# Default remains the frozen R15.1 output; R15_FIG_OUT redirects regeneration
# (used by the IEEE submission candidate) without touching the frozen figures.
OUT = Path(os.environ.get("R15_FIG_OUT", ROOT / "paper" / "r15_fidelity" / "figures"))
FAMILIES = ("burgers", "poisson", "allen_cahn")
ARCH = {"burgers": "fourier", "poisson": "tanh", "allen_cahn": "fourier"}
COLORS = {"burgers": "#1f6feb", "poisson": "#d29922", "allen_cahn": "#8250df"}


def _load(rel):
    return json.loads((ROOT / rel).read_text())


def fig_framework():
    fig, ax = plt.subplots(figsize=(9.4, 4.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.5); ax.axis("off")
    boxes = [
        (0.3, 3.1, 2.0, 0.78, "Frozen PINN\n$f_\\theta$"),
        (2.8, 3.1, 2.0, 0.78, "Hidden\nactivation $h$"),
        (5.3, 3.1, 2.0, 0.78, "DAS alignment\n$Q$, $k=1$"),
        (7.8, 3.1, 1.9, 0.78, "Interchange\n$h_{cf}=(I-P)h_b+Ph_s$"),
        (0.3, 1.85, 2.0, 0.78, "Target field\n$\\hat u_b$"),
        (2.8, 1.85, 2.0, 0.78, "Direct source\n$u_{src}=f_\\theta(z_s)$"),
        (5.3, 1.85, 2.0, 0.78, "Counterfactual\n$\\hat u_{cf}$"),
    ]
    for x, y, w, h, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    linewidth=1.2, edgecolor="#333", facecolor="#f5f5f5"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)
    ax.add_patch(FancyBboxPatch((0.3, 0.45), 9.4, 0.9, boxstyle="round,pad=0.05",
                                linewidth=1.2, edgecolor="#333", facecolor="#eef3fb"))
    ax.text(5.0, 1.09, "Four fidelity dimensions, evaluated separately",
            ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(5.0, 0.78, "direct-source agreement (amended primary)  $\\cdot$  "
            "reference accuracy  $\\cdot$  derivative fidelity  $\\cdot$  PDE residual",
            ha="center", va="center", fontsize=8)
    ax.text(5.0, 0.56, "Distribution and BC/IC: diagnostics only; BC/IC are not terms "
            "in the alignment objective", ha="center", va="center", fontsize=7.5,
            style="italic")
    arrows = [((2.3, 3.49), (2.8, 3.49)), ((4.8, 3.49), (5.3, 3.49)),
              ((7.3, 3.49), (7.8, 3.49)),
              ((1.3, 3.1), (1.3, 2.63)), ((1.9, 3.1), (3.3, 2.63)),
              ((8.75, 3.1), (6.3, 2.63)),
              ((1.3, 1.85), (1.3, 1.35)), ((3.8, 1.85), (3.8, 1.35)),
              ((6.3, 1.85), (6.3, 1.35))]
    for a, b in arrows:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="->", mutation_scale=12,
                                     linewidth=1.2, color="#333"))
    ax.text(5.0, 4.22, "Intervention and evaluation framework", ha="center",
            fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "architecture_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def _fields_for(family, seed=7):
    cfg = R11Config(pde=family, arch=ARCH[family], seed=seed)
    pde = _build_pde(cfg)
    model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    width = capture_activation(model, torch.zeros(4, pde.input_dim).to(DEVICE),
                               cfg.layer_index).shape[1]
    aligner = DASAligner(width, k=1, init_seed=seed).to(DEVICE, DTYPE)
    state = torch.load(BASE / family / f"seed{seed}" / "pde_norm_init0.pt",
                       map_location=DEVICE, weights_only=True)
    aligner.load_state_dict(state)
    aligner.eval()
    vals = splits["all"].reshape(-1).to(DEVICE)
    base_p, src_p = vals[-1], vals[0]
    n = 200
    x = torch.linspace(pde.left, pde.right, n, device=DEVICE, dtype=DTYPE).reshape(-1, 1)
    if family == "poisson":
        z_b = pde.make_input(x, base_p.repeat(n).reshape(-1, 1))
        z_s = pde.make_input(x, src_p.repeat(n).reshape(-1, 1))
    else:
        t = torch.full((n, 1), 0.5, device=DEVICE, dtype=DTYPE)
        coords = torch.cat([t, x], dim=1)
        z_b = pde.make_input(coords, base_p.repeat(n).reshape(-1, 1))
        z_s = pde.make_input(coords, src_p.repeat(n).reshape(-1, 1))
    with torch.no_grad():
        target = model(z_b)
        source = model(z_s)
        h_s = capture_activation(model, z_s, cfg.layer_index)
        hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            cf = model(z_b)
        finally:
            handle.remove()
    return x.cpu().numpy(), target.cpu().numpy(), source.cpu().numpy(), cf.cpu().numpy()


def fig_fields():
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2))
    for j, fam in enumerate(FAMILIES):
        x, target, source, cf = _fields_for(fam)
        ax = axes[0, j]
        ax.plot(x, source, color="k", lw=1.6, label="source (direct)")
        ax.plot(x, target, color="#888", ls="--", lw=1.2, label="target")
        ax.plot(x, cf, color=COLORS[fam], lw=1.4, label="intervened")
        ax.set_title(fam.replace("_", "-"))
        ax.set_xlabel("$x$"); ax.set_ylabel("$u$")
        if j == 0:
            ax.legend(fontsize=7, frameon=False)
        e = axes[1, j]
        e.plot(x, (cf - source).ravel(), color=COLORS[fam], lw=1.2)
        e.axhline(0, color="k", lw=0.6)
        e.set_xlabel("$x$"); e.set_ylabel("intervened $- $ source")
    fig.suptitle("Representative field counterfactuals (t=0.5 where applicable)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "field_counterfactuals.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_derivative():
    fams, std, cand = [], [], []
    for fam in FAMILIES:
        vals_s, vals_c = [], []
        for seed in (7, 11, 22, 33, 42, 123):
            d = BASE / fam / f"seed{seed}"
            per_seed_s, per_seed_c = [], []
            for k in range(3):
                s = json.loads((d / f"standard_raw_init{k}.json").read_text())
                c = json.loads((d / f"pde_norm_init{k}.json").read_text())
                per_seed_s.append(s["test"]["derivative_relative_errors"]["u_xx"])
                per_seed_c.append(c["test"]["derivative_relative_errors"]["u_xx"])
            vals_s.append(np.mean(per_seed_s))
            vals_c.append(np.mean(per_seed_c))
        fams.append(fam.replace("_", "-"))
        std.append(np.median(vals_s)); cand.append(np.median(vals_c))
    d = _load("runs/r14_replication/r14_6_derivative/burgers/analysis/summary.json")
    der = d["delta_uxx_rel"]["median"]
    lo = d["delta_uxx_rel"]["bootstrap"]["lo"]
    hi = d["delta_uxx_rel"]["bootstrap"]["hi"]
    per = [r["delta_uxx_rel"] for r in d["per_checkpoint"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    idx = np.arange(len(fams)); w = 0.36
    a.bar(idx - w / 2, std, w, label="Standard", color="#999")
    a.bar(idx + w / 2, cand, w, label="PDE-reweighted", color="#1f6feb")
    a.set_xticks(idx); a.set_xticklabels(fams)
    a.set_ylabel("median relative $u_{xx}$ error")
    a.legend(frameon=False, fontsize=8)
    b.hlines(der, -0.22, 0.22, color="#d29922", lw=4, label="median")
    b.errorbar([0], [der], yerr=[[der - lo], [hi - der]], fmt="none",
               ecolor="#333", elinewidth=1.4, capsize=5, capthick=1.2,
               label="90% CI")
    jitter = np.linspace(-0.11, 0.11, len(per))
    b.scatter(jitter, per, s=26, color="#333", zorder=3, label="checkpoint")
    b.axhline(0, color="k", lw=0.6)
    b.set_xlim(-0.55, 0.55)
    b.set_xticks([0]); b.set_xticklabels(["derivative-aware"])
    b.set_ylabel("$\\Delta u_{xx}$ (relative)")
    b.set_title("Burgers derivative objective")
    b.text(0.02, 0.04, "6/6 improve", transform=b.transAxes, fontsize=8,
           color="#333")
    b.legend(frameon=False, fontsize=7, loc="lower left", ncol=3,
             bbox_to_anchor=(0.0, -0.33))
    fig.tight_layout()
    fig.savefig(OUT / "derivative_fidelity.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_distribution():
    import csv
    with open(ROOT / "paper/r15_fidelity/supplementary/distribution.csv") as f:
        rows = list(csv.DictReader(f))
    fams = ["burgers", "poisson", "allen_cahn"]
    m = [np.median([float(r["delta_excess_mahalanobis"]) for r in rows
                    if r["family"] == f]) for f in fams]
    t = [np.median([float(r["delta_conditional_target"]) for r in rows
                    if r["family"] == f]) for f in fams]
    idx = np.arange(len(fams)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar(idx - w / 2, m, w, label="excess Mahalanobis", color="#8250df")
    ax.bar(idx + w / 2, t, w, label="conditional target", color="#1f6feb")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(idx); ax.set_xticklabels([f.replace("_", "-") for f in fams])
    ax.set_ylabel("median change (candidate $-$ standard)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "activation_distribution.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_cross_pde():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for fam in FAMILIES:
        d = _load(f"runs/r14_replication/{fam}/analysis_n6/summary.json")
        rows = d["per_checkpoint_primary"]
        axes[0].plot(np.arange(len(rows)),
                     [r["delta_pde_rel"] * 100 for r in rows], "o",
                     color=COLORS[fam], label=fam.replace("_", "-"), alpha=0.8)
        axes[1].plot(np.arange(len(rows)),
                     [r["delta_field"] for r in rows], "o",
                     color=COLORS[fam], alpha=0.8)
        axes[0].axhline(np.median([r["delta_pde_rel"] * 100 for r in rows]),
                        color=COLORS[fam], lw=0.8, ls="--", alpha=0.6)
        axes[1].axhline(np.median([r["delta_field"] for r in rows]),
                        color=COLORS[fam], lw=0.8, ls="--", alpha=0.6)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("$\\Delta$PDE (\\%)")
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_ylabel("$\\Delta$field")
    for ax in axes:
        ax.set_xlabel("checkpoint index")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "cross_pde_effects.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_layers():
    d = _load("runs/r14_replication/statistics/r14_7_summary.json")
    layers = d["layers_burgers_fourier"]
    ks = ["0", "1", "2"]
    pde = [layers[k]["summary"]["median_delta_pde_rel"] * 100 for k in ks]
    field = [layers[k]["summary"]["median_delta_field"] for k in ks]
    idx = np.arange(3); w = 0.36
    fig, ax1 = plt.subplots(figsize=(6.5, 3.6))
    ax1.bar(idx - w / 2, pde, w, color="#1f6feb", label="$\\Delta$PDE (\\%)")
    ax1.set_ylabel("$\\Delta$PDE (\\%)")
    ax1.set_xticks(idx); ax1.set_xticklabels([f"layer {k}" for k in ks])
    ax2 = ax1.twinx()
    ax2.bar(idx + w / 2, field, w, color="#d29922", label="$\\Delta$field")
    ax2.set_ylabel("$\\Delta$field")
    ax1.axhline(0, color="k", lw=0.6)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "layer_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def _validate():
    for fam in FAMILIES:
        for seed in (7, 11, 22, 33, 42, 123):
            for mode in ("standard_raw", "pde_norm"):
                for k in range(3):
                    p = BASE / fam / f"seed{seed}" / f"{mode}_init{k}.json"
                    if not p.exists():
                        raise SystemExit(f"missing run: {p}")
                    d = json.loads(p.read_text())
                    if d.get("source_path") != "coupled" or not d.get("frozen_pinn_unchanged"):
                        raise SystemExit(f"invalid run metadata: {p}")
    d = _load("runs/r14_replication/r14_6_derivative/burgers/analysis/summary.json")
    if len(d["per_checkpoint"]) != 6:
        raise SystemExit("derivative cohort incomplete")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _validate()
    fig_framework()
    fig_fields()
    fig_derivative()
    fig_distribution()
    fig_cross_pde()
    fig_layers()
    print(f"wrote 6 figures to {OUT}")


if __name__ == "__main__":
    main()
