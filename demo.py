"""
Terminal demo of the quantum layer project

Run as follows:
    conda activate quantum
    python demo.py                    # press Enter to move between parts
    python demo.py --no-pause         # run straight through (for recording)
    python demo.py --cls "dark dune"  # pick the class of the example image

Parts:
  1. The data        what the test set looks like
  2. The circuit     the quantum layer printed gate by gate
  3. One image       an unseen Mars image through the trained quantum layer,
                     step by step, next to the classical control
  4. Whole test set  accuracy of both, computed live
  5. The cost        memory and time of one training step, measured live,
                     basic simulator vs C++ simulator, 10 vs 16 qubits

Needs: features.pt and a saved quantum model in shot_runs/ (made by the
`shots` command). The classical control is trained on the spot.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

CLASS_NAMES = ["other", "crater", "dark dune", "slope streak",
               "bright dune", "impact ejecta", "swiss cheese", "spider"]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

USE_COLOR = sys.stdout.isatty()
def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text
BOLD, DIM, BLUE, RUST, GREEN, RED = "1", "2", "34", "33", "32", "31"


def header(n, title):
    print("\n" + c("=" * 70, DIM))
    print(c(f" {n}. {title}", BOLD))
    print(c("=" * 70, DIM))


def pause(args):
    if not args.no_pause:
        input(c("\n  [Enter] to continue ", DIM))


def bar(value, lo, hi, width=24, color=BLUE):
    """Text bar for a value in lo..hi. For lo<0 it grows from the middle."""
    value = max(lo, min(hi, value))
    if lo < 0:
        half = width // 2
        k = int(round(abs(value) / hi * half))
        left = " " * half if value >= 0 else " " * (half - k) + "█" * k
        right = "█" * k + " " * (half - k) if value >= 0 else " " * half
        return c(left, color) + c("│", DIM) + c(right, color)
    k = int(round((value - lo) / (hi - lo) * width))
    return c("█" * k, color) + " " * (width - k)


# Measuring cost in a fresh process (so memory numbers don't mix)
def rss_mb(field):
    for line in open("/proc/self/status"):
        if line.startswith(field):
            return int(line.split()[1]) / 1024
    return 0.0


def cost_child(qubits, sim):
    import qlayer_hirise as q
    torch.manual_seed(0)
    layer = q.quantum_layer(qubits, 4, sim)
    try:                                   # reset the peak-memory counter (Linux)
        open("/proc/self/clear_refs", "w").write("5")
    except OSError:
        pass
    before = rss_mb("VmRSS:")
    x = torch.rand(32, qubits) * np.pi - np.pi / 2
    layer.zero_grad(); layer(x).sum().backward()          # warm-up
    t = time.perf_counter()
    layer.zero_grad(); layer(x).sum().backward()
    step = time.perf_counter() - t
    print(json.dumps({"memory_mb": round(rss_mb("VmHWM:") - before, 1), "step_s": round(step, 3)}))


def measure(qubits, sim):
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "_cost",
                          str(qubits), sim], capture_output=True, text=True, cwd=HERE)
    try:
        return json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        return None



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="shot_runs/quantum_10q_default_smallinit_noent_s0.pt")
    p.add_argument("--cls", default="crater", help="class of the example image")
    p.add_argument("--seed", type=int, default=0, help="which example of that class")
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--skip-cost", action="store_true")
    p.add_argument("--cost-qubits", type=int, nargs="+", default=[10, 16])
    args = p.parse_args()

    import warnings
    warnings.filterwarnings("ignore")
    import qlayer_hirise as q
    import pennylane as qml

    data = torch.load(q.FEATURES_FILE)
    x_tr, y_tr = data["train"]
    x_te, y_te = data["test"]

    # 1. Data
    header(1, "The data: NASA HiRISE Mars images, 8 classes")
    print(f"  Each image has already been turned into {x_te.shape[1]:,} numbers by MobileNetV2.")
    print(f"  Test set: {len(y_te):,} images from orbital photos never used in training.\n")
    counts = [int((y_te == k).sum()) for k in range(8)]
    for k, n in enumerate(counts):
        print(f"  {CLASS_NAMES[k]:<14}{n:>6}  {bar(np.log10(n + 1), 0, np.log10(max(counts) + 1), 30, DIM)}")
    print(c(f"\n  (bars on a log scale: \"other\" is {counts[0] / len(y_te):.0%} of the test set)", DIM))
    pause(args)

    # 2. Circuit
    header(2, "The quantum layer, gate by gate")
    print("  Shown with 4 qubits and 1 round; the real layer has 10 qubits and 4 rounds.\n")
    small = q.quantum_layer(4, 1, "default", "small", entangle=True)
    try:
        drawing = qml.draw(small.qnode, level="device", decimals=2)(
            torch.tensor([0.6, -1.2, 1.0, 0.3]), small.weights.detach())
    except Exception:
        drawing = qml.draw(small.qnode)(torch.tensor([0.6, -1.2, 1.0, 0.3]), small.weights.detach())
    print("  " + drawing.replace("\n", "\n  "))
    print(f"""
  {c('RY(x)', BOLD)}  load (first column): each input number turns one qubit
  {c('●─╭X', BOLD)}   CNOT: links neighbouring qubits (entanglement)
  {c('RY(θ)', BOLD)}  learn (last column): trainable rotation; 10 qubits x 4 rounds = 40 angles
  {c('<Z>', BOLD)}    read: one value per qubit, from -1 to +1""")
    pause(args)

    # 3. One image
    header(3, "One unseen Mars image through the trained quantum layer")
    if not os.path.exists(args.model):
        sys.exit(f"  No saved model at {args.model}. Run: python qlayer_hirise.py shots ...")
    saved = torch.load(args.model)
    nq = saved["qubits"]
    qmodel = q.quantum_head(nq, saved["layers"], "default", saved["init"], saved["entangle"])
    qmodel.load_state_dict(saved["state"]); qmodel.eval()
    ent = "with" if saved["entangle"] else "without"
    print(f"  Model: {nq} qubits, {saved['layers']} rounds, {ent} CNOTs (trained earlier, loaded from disk)")

    print(c("  Training the classical control (same squeeze, small normal layer)...", DIM), flush=True)
    torch.manual_seed(0)
    ctrl = q.bottleneck_head(nq)
    opt = torch.optim.Adam(ctrl.parameters(), lr=0.01)
    w = torch.tensor([1 / max(1, int((y_tr == k).sum())) ** 0.5 for k in range(8)])
    w = w / w.mean()
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    for epoch in range(30):
        perm = torch.randperm(len(y_tr))
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            opt.zero_grad(); lossf(ctrl(x_tr[idx]), y_tr[idx]).backward(); opt.step()
    ctrl.eval()

    if args.cls not in CLASS_NAMES:
        sys.exit(f"  --cls must be one of: {', '.join(CLASS_NAMES)}")
    k_cls = CLASS_NAMES.index(args.cls)
    pool = torch.nonzero(y_te == k_cls).flatten()
    i = int(pool[np.random.default_rng(args.seed).integers(len(pool))])
    x = x_te[i:i + 1]
    print(f"\n  Test image #{i}   true class: {c(CLASS_NAMES[k_cls], BOLD)}\n")

    with torch.no_grad():
        angles = qmodel[2](qmodel[1](qmodel[0](x)))[0]
        t = time.perf_counter()
        qubits_out = qmodel[3](angles.unsqueeze(0))[0]
        q_ms = (time.perf_counter() - t) * 1000
        scores_q = torch.softmax(qmodel[4](qubits_out.unsqueeze(0)), dim=1)[0]
        scores_c = torch.softmax(ctrl(x), dim=1)[0]

    print(c(f"  Step A: squeeze {x.shape[1]:,} numbers down to {nq} rotation angles", BOLD))
    print("          " + "  ".join(f"{a:+.2f}" for a in angles.tolist()))
    print(c(f"\n  Step B: run the {nq}-qubit circuit ({q_ms:.1f} ms on the simulator); read each qubit", BOLD))
    for j, v in enumerate(qubits_out.tolist()):
        print(f"          qubit {j:<2} {v:+.2f}  -1 {bar(v, -1, 1)} +1")
    print(c("\n  Step C: a classical layer turns the qubit values into 8 class scores", BOLD))
    print(f"          {'':<14}{'quantum':<30}{'classical control'}")
    for k in range(8):
        mark = c(" <- true class", GREEN) if k == k_cls else ""
        print(f"          {CLASS_NAMES[k]:<14}{scores_q[k]*100:5.1f}% {bar(scores_q[k].item(), 0, 1, 20)}"
              f"   {scores_c[k]*100:5.1f}% {bar(scores_c[k].item(), 0, 1, 20, RUST)}{mark}")
    for name, s in (("Quantum", scores_q), ("Control", scores_c)):
        guess = int(s.argmax())
        ok = c("correct", GREEN) if guess == k_cls else c("wrong", RED)
        print(f"\n  {name} says: {c(CLASS_NAMES[guess], BOLD)} ({ok})", end="")
    print()
    pause(args)

    # 4. Whole test set 
    header(4, f"The whole test set ({len(y_te):,} unseen images)")
    def scores(model):
        with torch.no_grad():
            pred = torch.cat([model(x_te[j:j + 256]).argmax(1) for j in range(0, len(x_te), 256)])
        per = [(pred[y_te == k] == k).float().mean().item() for k in range(8) if (y_te == k).any()]
        return (pred == y_te).float().mean().item(), float(np.mean(per))
    t = time.perf_counter(); acc_q, mac_q = scores(qmodel); tq = time.perf_counter() - t
    t = time.perf_counter(); acc_c, mac_c = scores(ctrl); tc = time.perf_counter() - t
    print(f"  {'':<22}{'plain accuracy':>16}{'macro accuracy':>16}{'time':>10}")
    print(f"  {'Quantum layer':<22}{acc_q:>16.3f}{mac_q:>16.3f}{tq:>9.2f}s")
    print(f"  {'Classical control':<22}{acc_c:>16.3f}{mac_c:>16.3f}{tc:>9.2f}s")
    print(c("\n  Macro = average over the 8 classes (always guessing \"other\" scores 0.125).", DIM))
    print(c("  One run each here; over 10 runs the two are within noise (0.409 vs 0.381).", DIM))
    pause(args)

    # 5. Cost
    if not args.skip_cost:
        header(5, "The cost: simulating qubits on a normal computer (measured now)")
        print("  One training step of the quantum layer alone, batch of 32.\n")
        print(f"  {'qubits':<8}{'simulator':<26}{'extra memory':>14}{'time':>10}")
        for nqb in args.cost_qubits:
            for sim, label in (("default", "basic (stores states)"), ("lightning", "C++ (recomputes)")):
                print(f"  {nqb:<8}{label:<26}", end="", flush=True)
                r = measure(nqb, sim)
                if r is None:
                    print(c("   failed", RED))
                else:
                    print(f"{r['memory_mb']:>11,.1f} MB{r['step_s']:>9.3f}s")
        state = 2 ** max(args.cost_qubits) * 16 / 1e6
        print(c(f"\n  For comparison: the {max(args.cost_qubits)}-qubit quantum state itself is only {state:.2f} MB.", DIM))
    print(c("\n  Demo done.\n", BOLD))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_cost":
        import warnings
        warnings.filterwarnings("ignore")
        cost_child(int(sys.argv[2]), sys.argv[3])
    else:
        main()