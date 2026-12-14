"""
Reads (all written earlier by qlayer_hirise.py):
    runs/*.json           training runs (accuracy, per-class accuracy, timing)
    runs/probe_*.json     simulator cost probe (if missing here, it also looks in
                          ~/exotic_quantum/runs: cost does not depend on the split)
    shot_runs/shots_*.json  shots test
    features.pt           only to count test images per class

Writes into figures/ (PNG for slides, PDF for papers):
    fig1_accuracy        macro accuracy vs width: quantum (with/without CNOTs),
                         classical control, plain classical layer
    fig2_per_class       per-class test accuracy, 10 qubits vs control vs plain
    fig3_cost            training memory and time per step vs qubits, both simulators
    fig4_shots           accuracy and agreement with exact vs shots per image
Every figure prints the numbers it plots, so you can check them against the slides.
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

CLASS_NAMES = ["other", "crater", "dark dune", "slope streak",
               "bright dune", "impact ejecta", "swiss cheese", "spider"]
BLUE, BLUE_LIGHT, RUST, INK, GRID = "#2E5BBF", "#8FB0F2", "#B4472A", "#1F1D26", "#D6CDC0"
OUT = "figures"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def plain_log(ax, axis="y", unit=""):
    """Log axis with plain tick labels (10, 100, 1,000) instead of 10^n."""
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}{unit}" if v >= 1 else f"{v:g}{unit}")
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_formatter(fmt)
    a.set_minor_formatter(NullFormatter())


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    if not fig.legends:
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print(f"  saved {OUT}/{name}.png and .pdf\n")


def load_runs():
    runs = []
    for p in glob.glob("runs/*.json"):
        if os.path.basename(p).startswith("probe_"):
            continue
        r = json.load(open(p))
        if r.get("train_frac", 1.0) != 1.0:
            continue
        if r["head"] == "quantum":
            r["variant"] = "noent" if r.get("entangled", True) is False else "ent"
            if r.get("init", "small") != "small":
                continue                     
        runs.append(r)
    return runs


def stats(rows, key="macro_accuracy"):
    v = [r[key] for r in rows]
    return float(np.mean(v)), float(np.std(v)), len(v)


def fig_accuracy(runs):
    print("Figure 1: macro accuracy vs width")
    widths = sorted({r["qubits"] for r in runs if r["head"] != "classical"})
    series = [("Quantum, with CNOTs", lambda r: r["head"] == "quantum" and r["variant"] == "ent", BLUE_LIGHT, "o", -0.25),
              ("Quantum, no CNOTs", lambda r: r["head"] == "quantum" and r["variant"] == "noent", BLUE, "o", 0.0),
              ("Classical control (same width)", lambda r: r["head"] == "bottleneck", RUST, "s", 0.25)]
    fig, ax = plt.subplots(figsize=(9, 6.2))
    plain = [r for r in runs if r["head"] == "classical"]
    if plain:
        m, s, n = stats(plain)
        ax.axhspan(m - s, m + s, color=INK, alpha=0.08, lw=0)
        ax.axhline(m, color=INK, ls="--", lw=2, label=f"Plain classical layer, no squeeze ({n} runs)")
        print(f"  plain classical: {m:.3f} ± {s:.3f} ({n} runs)")
    for label, keep, color, marker, dx in series:
        xs, ms, ss = [], [], []
        for w in widths:
            rows = [r for r in runs if keep(r) and r["qubits"] == w]
            if rows:
                m, s, n = stats(rows)
                xs.append(w + dx); ms.append(m); ss.append(s)
                print(f"  {label:32s} {w:>2} wide: {m:.3f} ± {s:.3f} ({n} runs)")
        if xs:
            ax.errorbar(xs, ms, yerr=ss, color=color, marker=marker, ms=9, lw=2,
                        capsize=5, label=label)
    ax.set_xticks(widths)
    ax.set_xticklabels([f"{w}" for w in widths])
    ax.set_xlabel("Qubits (or neurons, for the classical control)")
    ax.set_ylabel("Macro accuracy (test, unseen Mars scenes)")
    ax.set_title("Quantum and classical layers of the same width are within noise")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=11)
    ax.text(0.01, 0.01, "Error bars and band: ± 1 std across runs", transform=ax.transAxes,
            fontsize=10, color="#4E4A57")
    save(fig, "fig1_accuracy")


def fig_per_class(runs, width=10):
    print(f"Figure 2: per-class accuracy at {width}")
    groups = [("Quantum, no CNOTs", lambda r: r["head"] == "quantum" and r["variant"] == "noent" and r["qubits"] == width, BLUE),
              ("Classical control", lambda r: r["head"] == "bottleneck" and r["qubits"] == width, RUST),
              ("Plain classical", lambda r: r["head"] == "classical", "#8A8494")]
    counts = None
    try:
        import torch
        y_te = torch.load("features.pt")["test"][1]
        counts = [int((y_te == c).sum()) for c in range(len(CLASS_NAMES))]
    except Exception as e:                                 
        print(f"  (could not count test images from features.pt: {e})")
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(CLASS_NAMES))
    bw = 0.27
    for i, (label, keep, color) in enumerate(groups):
        rows = [r for r in runs if keep(r) and "per_class_test" in r]
        if not rows:
            print(f"  {label}: no runs with per-class results")
            continue
        vals = np.array([[r["per_class_test"].get(str(c), np.nan) for c in range(len(CLASS_NAMES))]
                         for r in rows])
        mean, std = np.nanmean(vals, axis=0), np.nanstd(vals, axis=0)
        ax.bar(x + (i - 1) * bw, mean, bw, yerr=std, color=color, capsize=3,
               error_kw={"lw": 1, "ecolor": "#4E4A57"}, label=f"{label} ({len(rows)} runs)")
        print(f"  {label:18s} " + "  ".join(f"{CLASS_NAMES[c][:6]} {mean[c]:.2f}" for c in range(len(CLASS_NAMES))))
    names = [f"{n}\n(n={counts[c]})" if counts else n for c, n in enumerate(CLASS_NAMES)]
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test accuracy for that class")
    ax.set_title(f"Per-class accuracy at width {width} (n = test images per class)")
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(axis="x", visible=False)
    save(fig, "fig2_per_class")


def fig_cost():
    print("Figure 3: simulation cost")
    probes = []
    for d in ("runs", os.path.expanduser("~/exotic_quantum/runs")):
        probes = [json.load(open(p)) for p in glob.glob(f"{d}/probe_*.json")]
        if probes:
            print(f"  using probe results from {d}")
            break
    if not probes:
        print("  no probe_*.json found; skipping (run: python qlayer_hirise.py probe)")
        return
    names = {"default": ("Basic simulator (backprop, stores states)", RUST, "o"),
             "lightning": ("C++ simulator (adjoint, recomputes)", BLUE, "s")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for sim, (label, color, marker) in names.items():
        rs = sorted([p for p in probes if p["simulator"] == sim], key=lambda p: p["qubits"])
        if not rs:
            continue
        q = [p["qubits"] for p in rs]
        mem = [max(p["quantum_memory_mb"], 0.1) for p in rs]
        step = [p["train_step_s"] for p in rs]
        axes[0].plot(q, mem, color=color, marker=marker, lw=2.5, ms=8, label=label)
        axes[1].plot(q, step, color=color, marker=marker, lw=2.5, ms=8, label=label)
        for p in rs:
            print(f"  {sim:9s} {p['qubits']:>2} qubits: memory {p['quantum_memory_mb']:>8.1f} MB, "
                  f"step {p['train_step_s']:.3f} s, state {p['statevector_mb']:.3f} MB")
    qs = sorted({p["qubits"] for p in probes})
    axes[0].plot(qs, [(2 ** q) * 16 / 1e6 for q in qs], color="#8A8494", ls=":", lw=2,
                 label="One quantum state (2ⁿ × 16 bytes)")
    axes[0].set_yscale("log")
    plain_log(axes[0], unit=" MB")
    axes[0].set_ylabel("Memory used by a training step (log)")
    axes[0].set_title("Memory")
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
    axes[1].yaxis.set_minor_formatter(NullFormatter())     
    axes[1].set_ylabel("Time per training step, batch of 32 (log)")
    axes[1].set_title("Time")
    for ax in axes:
        ax.set_xlabel("Qubits")
        ax.set_xticks(qs)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=11)
    fig.suptitle("Simulating the quantum layer on a classical server", fontsize=15)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig3_cost")


def fig_shots():
    print("Figure 4: shots")
    rows = [r for p in glob.glob("shot_runs/shots_*.json") for r in json.load(open(p))]
    if not rows:
        print("  no shot_runs/shots_*.json found; skipping")
        return
    exact = [r for r in rows if r["shots"] == 0]
    shots = sorted({r["shots"] for r in rows if r["shots"] > 0})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    m = [np.mean([r["macro_accuracy"] for r in rows if r["shots"] == s]) for s in shots]
    sd = [np.std([r["macro_accuracy"] for r in rows if r["shots"] == s]) for s in shots]
    same = [100 * np.mean([r["same_as_exact"] for r in rows if r["shots"] == s]) for s in shots]
    em = np.mean([r["macro_accuracy"] for r in exact])
    axes[0].errorbar(shots, m, yerr=sd, color=BLUE, marker="o", ms=8, lw=2.5, capsize=5,
                     label="With shots (measured)")
    axes[0].axhline(em, color=INK, ls="--", lw=2, label="Exact simulator")
    axes[0].set_ylabel("Macro accuracy (test)")
    axes[0].set_ylim(em - 0.1, em + 0.05)
    axes[0].set_title("Accuracy")
    axes[0].legend(fontsize=11, loc="lower right")
    axes[1].plot(shots, same, color=BLUE, marker="o", ms=8, lw=2.5)
    axes[1].set_ylim(min(95, min(same) - 1), 100.5)
    axes[1].set_ylabel("Same answer as exact (% of test images)")
    axes[1].set_title("Agreement with the exact simulator")
    for ax in axes:
        ax.set_xscale("log")
        plain_log(ax, axis="x")
        ax.set_xlabel("Shots per image (repeated measurements)")
    for s, a, b in zip(shots, m, same):
        print(f"  {s:>6} shots: macro {a:.3f}, same as exact {b:.1f}%")
    print(f"  exact:        macro {em:.3f}")
    q = rows[0].get("qubits", "?")
    fig.suptitle(f"{q}-qubit layer tested as a real chip would read it", fontsize=15)
    save(fig, "fig4_shots")


if __name__ == "__main__":
    runs = load_runs()
    print(f"Found {len(runs)} full-data runs in runs/\n")
    if runs:
        fig_accuracy(runs)
        fig_per_class(runs)
    fig_cost()
    fig_shots()
    print(f"Done and saved in {OUT}/ folder")