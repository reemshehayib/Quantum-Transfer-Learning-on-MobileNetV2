"""
Adding a Quantum Layer to a Space CNN (MobileNetV2 + HiRISE)

STEPS (run in order)

  extract   Run every HiRISE image through a frozen MobileNetV2 once and save
            the 1280-number feature vector of each image (features.pt).

  train     Train ONE new last layer on those features and save its results
            in runs/. Three kinds of last layer (--head):
              classical  : 1280 -> 8 classes                (the baseline)
              bottleneck : 1280 -> n -> small classical layer -> 8
              quantum    : 1280 -> n -> QUANTUM LAYER (n qubits) -> 8
            "bottleneck" is the fair control for "quantum": same squeeze to
            n numbers, but a classical layer where the qubits would be. If the
            quantum version beats it, the qubits are adding something.

  sweep     Runs `train` for every head, qubit count and seed you list.
            Already-finished runs are skipped, so you can stop and restart.

  probe     Measures the COST of the quantum layer only (no full training):
            time for one training step, time to classify one image, and peak
            memory, for larger qubit counts (e.g. up to 16-18) and for two
            simulators. Fast, because it skips training.

  datasweep Small-data experiment: trains classical, bottleneck and quantum
            on only a FRACTION of the training images (e.g. 1%, 5%, 10%,
            25%, 100%), always testing on the same full test set. Tests the
            claim that quantum models generalize well from little data.

  faults    Fault-injection experiment: trains and saves a quantum model and
            its classical bottleneck control, then flips bits (32-bit float)
            in the quantum layer's angles vs in the classical layer that
            replaces it, and measures accuracy drop and crashes (NaN/Inf).
            Writes faults_summary.csv and fig_faults.png.

  shots     What if the quantum layer ran on a real chip? Trains a quantum
            model normally, then tests it with 10..10000 "shots" (repeated
            measurements) per image instead of exact simulator outputs.
            Writes shots_summary.csv and fig_shots.png.

  summarize Reads everything in runs/ and writes:
              results_all.csv, results_summary.csv  (mean and spread over seeds)
              fig_accuracy.png  (accuracy vs qubits: quantum vs bottleneck)
              fig_cost.png      (time and memory vs qubits, per simulator)
              fig_datasize.png  (accuracy vs amount of training data)

NO ENTANGLEMENT (--no-entangle)
  Removes the CNOT gates, so the qubits never interact. If accuracy stays the
  same, the "quantum" part behaves like a few independent classical units.

QUANTUM STARTING ANGLES (--init)
  uniform : random angles anywhere in 0..2*pi (PennyLane's default)
  small   : angles near zero, so training starts from a responsive point
            (fixes runs that got stuck predicting only "other")

TYPICAL ORDER
  python qlayer_hirise.py sweep --qubits 4 6 8 10 --seeds 0 1 2 --init small
  python qlayer_hirise.py datasweep --qubits 8 --seeds 0 1 2 --init small
  python qlayer_hirise.py probe --qubits 4 6 8 10 12 14 16
  python qlayer_hirise.py summarize

Add --fake to `extract` to test with random data (no dataset needed).
"""

import argparse
import csv
import glob
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import pennylane as qml

FEATURES_FILE = "features.pt"
RUNS_DIR = "runs"
NUM_CLASSES = 8
FEATURE_SIZE = 1280  # MobileNetV2's last feature layer has 1280 numbers
SIMULATORS = {
    # Pure-Python simulator; gradients by ordinary backpropagation.
    "default": ("default.qubit", "backprop"),
    # C++ simulator; gradients by the "adjoint" method, which needs far less
    # memory but recomputes more. Comparing the two is an architecture question.
    "lightning": ("lightning.qubit", "adjoint"),
}


def peak_mb():
    """Highest memory this process has used so far (Linux reports kilobytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# First step is to turn images into feature vectors with a frozen MobileNetV2
def read_label_file(labels_path):
    """HiRISE v3 label file: one line per image, '<filename> <class number>'."""
    names, labels = [], []
    with open(labels_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                names.append(parts[0])
                labels.append(int(parts[1]))
    return names, np.array(labels)


AUGMENT_SUFFIXES = ("-r90", "-r180", "-r270", "-fh", "-fv", "-brt")


def original_crop(filename):
    """
    HiRISE stores each crop up to 7 times: the original plus rotated/flipped
    copies, e.g. ESP_011623_2100_RED-0069-r90.jpg. This returns the name of
    the original (ESP_011623_2100_RED-0069) so all copies can be kept together.
    """
    stem = os.path.splitext(filename)[0]
    for suffix in AUGMENT_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def orbital_photo(filename):
    """The HiRISE observation a crop was cut from, e.g. ESP_011623_2100."""
    return os.path.basename(filename).split("_RED")[0]


def make_split(groups, labels, require_all=False, tries=20000):
    """
    70 / 10 / 20 split of whole groups. With require_all, try many shuffles
    and keep the one where the WORST-served class is as close as possible to
    its fair share (70% / 10% / 20% of its images) in every split, so rare
    classes keep enough validation and test images.
    """
    unique_groups = np.unique(groups)
    classes = np.unique(labels)
    group_index = {g: i for i, g in enumerate(unique_groups)}
    gid = np.array([group_index[g] for g in groups])
    # images of each class in each group: shape (groups, classes)
    per_group = np.zeros((len(unique_groups), len(classes)), dtype=int)
    np.add.at(per_group, (gid, np.searchsorted(classes, labels)), 1)
    totals = per_group.sum(axis=0)
    shares = {"train": 0.7, "val": 0.1, "test": 0.2}

    best_score, best_order, best_attempt = -1.0, None, None
    for attempt in range(tries if require_all else 1):
        rng = np.random.default_rng(attempt)
        order = np.arange(len(unique_groups))
        rng.shuffle(order)
        if not require_all:
            best_order = order
            break
        a, b = int(0.7 * len(order)), int(0.8 * len(order))
        parts = {"train": order[:a], "val": order[a:b], "test": order[b:]}
        score = min(min(per_group[idx].sum(axis=0)[c] / (shares[k] * totals[c]), 1.0)
                    for k, idx in parts.items() for c in range(len(classes)))
        if score > best_score:
            best_score, best_order, best_attempt = score, order, attempt

    if require_all:
        if best_score <= 0:
            raise SystemExit("No split puts every class in train, val and test; "
                             "use --group-by crop instead.")
        print(f"Best of {tries} shuffles: attempt {best_attempt + 1}; the worst-served "
              f"class gets {best_score:.0%} of its fair share in some split")
    a, b = int(0.7 * len(best_order)), int(0.8 * len(best_order))
    names = unique_groups[best_order]
    part_of = {g: "train" for g in names[:a]}
    part_of.update({g: "val" for g in names[a:b]})
    part_of.update({g: "test" for g in names[b:]})
    where = np.array([part_of[g] for g in groups])
    split = {k: np.where(where == k)[0] for k in ("train", "val", "test")}
    return split, len(unique_groups)


def extract(args):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    if args.fake:
        # Random stand-in data with the same shapes as the real thing.
        n = 600
        labels = rng.integers(0, NUM_CLASSES, n)
        feats = torch.randn(n, FEATURE_SIZE) + torch.tensor(labels)[:, None] * 0.3
        groups = np.arange(n)
    else:
        from PIL import Image
        from torchvision import models, transforms

        names, labels = read_label_file(args.labels)

        # Skip any listed image that is not actually in the folder.
        present = [os.path.exists(os.path.join(args.images, nm)) for nm in names]
        missing = len(names) - sum(present)
        names = [nm for nm, ok in zip(names, present) if ok]
        labels = labels[np.array(present)]
        print(f"{len(names)} images found ({missing} listed but missing, skipped)")
        if args.group_by == "photo":
            groups = np.array([orbital_photo(nm) for nm in names])
        else:
            groups = np.array([original_crop(nm) for nm in names])
        # Pretrained on ImageNet; we keep it frozen (no training of the backbone).
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
        backbone = models.mobilenet_v2(weights=weights)
        backbone.classifier = nn.Identity()  # remove ImageNet's last layer
        backbone.eval()

        prep = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),  # HiRISE is grayscale
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        feats = []
        with torch.no_grad():
            for i in range(0, len(names), 64):
                batch = [prep(Image.open(os.path.join(args.images, nm)))
                         for nm in names[i:i + 64]]
                feats.append(backbone(torch.stack(batch)))
                print(f"  {min(i + 64, len(names))}/{len(names)} images", end="\r")
        feats = torch.cat(feats)
        print()

    # 70% train / 10% validation / 20% test
    split, n_groups = make_split(groups, np.asarray(labels),
                                 require_all=(args.group_by == "photo" and not args.fake))
    print("Images per split: " +
          ", ".join(f"{k} {len(v)}" for k, v in split.items()) +
          f"  ({n_groups} groups: {'orbital photos' if args.group_by == 'photo' else 'original crops'})")
    for c in range(NUM_CLASSES):
        counts = [int((np.asarray(labels)[split[k]] == c).sum()) for k in ("train", "val", "test")]
        print(f"  class {c}: train {counts[0]:>5}  val {counts[1]:>4}  test {counts[2]:>4}")
    labels = torch.tensor(labels)
    data = {k: (feats[idx], labels[idx]) for k, idx in split.items()}
    torch.save(data, FEATURES_FILE)
    print(f"Saved {len(labels)} feature vectors to {FEATURES_FILE}")



# The three kinds of last layer
class Squash(nn.Module):
    """Squeeze values into -pi/2 .. +pi/2 (used as rotation angles)."""
    def forward(self, x):
        return torch.tanh(x) * np.pi / 2


def classical_head():
    """Baseline: rescale the features, then one layer 1280 -> 8 classes."""
    return nn.Sequential(nn.LayerNorm(FEATURE_SIZE),
                         nn.Linear(FEATURE_SIZE, NUM_CLASSES))


def bottleneck_head(n):
    """
    Control for the quantum head: identical except that the quantum layer is
    replaced by a small classical layer (n numbers in, n numbers out).
    """
    return nn.Sequential(
        nn.LayerNorm(FEATURE_SIZE),
        nn.Linear(FEATURE_SIZE, n),
        Squash(),
        nn.Linear(n, n),
        nn.Tanh(),
        nn.Linear(n, NUM_CLASSES),
    )


def quantum_layer(n_qubits, n_layers, sim="default", init="uniform", entangle=True,
                  shots=None, shot_seed=None):
    """
    The quantum layer (Mari et al. 2020 design):
      1. each of the n input numbers sets the rotation angle of one qubit
      2. n_layers rounds of: CNOTs linking neighboring qubits, then one
         trainable rotation per qubit (these angles are what it learns)
      3. read one number (between -1 and +1) from each qubit
    init="small" starts the trainable angles near zero instead of anywhere
    in 0..2*pi, so training starts from a point where the output responds
    to the input.
    entangle=False removes the CNOTs: each qubit then works on its own.
    shots=None gives exact outputs (what a simulator can do). shots=N instead
    estimates each output from N repeated measurements, like a real quantum
    chip must (used only for testing a trained model, see `shots`).
    """
    device_name, diff_method = SIMULATORS[sim]
    qnode_kwargs = {}
    if shots is None:
        dev = qml.device(device_name, wires=n_qubits)
    else:
        dev = qml.device(device_name, wires=n_qubits, seed=shot_seed)
        diff_method = "parameter-shift"         # backprop needs exact outputs
        qnode_kwargs["shots"] = shots

    @qml.qnode(dev, interface="torch", diff_method=diff_method, **qnode_kwargs)
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        for layer in range(n_layers):
            if entangle:
                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            for q in range(n_qubits):
                qml.RY(weights[layer, q], wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    init_method = None
    if init == "small":
        init_method = {"weights": lambda t: nn.init.uniform_(t, -0.1, 0.1)}
    return qml.qnn.TorchLayer(circuit, {"weights": (n_layers, n_qubits)},
                              init_method=init_method)


def quantum_head(n_qubits, n_layers, sim="default", init="uniform", entangle=True,
                 shots=None, shot_seed=None):
    return nn.Sequential(
        # Rescale the features first. Without this, MobileNetV2's large
        # feature values push every rotation angle to its maximum, the quantum
        # layer stops responding, and the model only predicts "other".
        nn.LayerNorm(FEATURE_SIZE),
        nn.Linear(FEATURE_SIZE, n_qubits),
        Squash(),
        quantum_layer(n_qubits, n_layers, sim, init, entangle, shots, shot_seed),
        nn.Linear(n_qubits, NUM_CLASSES),
    )


def build_head(head, qubits, layers, sim, init, entangle=True):
    if head == "classical":
        return classical_head()
    if head == "bottleneck":
        return bottleneck_head(qubits)
    return quantum_head(qubits, layers, sim, init, entangle)


def run_name(head, qubits, sim, seed, init="uniform", frac=1.0, entangle=True):
    if head == "classical":
        name = "classical"
    elif head == "bottleneck":
        name = f"bottleneck_{qubits}n"
    else:
        name = f"quantum_{qubits}q_{sim}" + ("_smallinit" if init == "small" else "")
        if not entangle:
            name += "_noent"
    if frac < 1.0:
        name += f"_frac{frac:g}"
    return f"{name}_s{seed}"


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def quantum_param_count(model):
    """Trainable numbers inside the quantum layer itself (the rotation angles)."""
    return sum(p.numel() for m in model.modules()
               if isinstance(m, qml.qnn.TorchLayer) for p in m.parameters())


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    acc = (pred == y).float().mean().item()
    # Macro accuracy
    per_class = [(pred[y == c] == c).float().mean().item()
                 for c in range(NUM_CLASSES) if (y == c).any()]
    return acc, float(np.mean(per_class))


def take_fraction(x, y, frac, seed):
    """Keep `frac` of the training images, the same share from every class
    (at least one image per class), chosen at random with the given seed."""
    if frac >= 1.0:
        return x, y
    rng = np.random.default_rng(1000 + seed)
    keep = []
    for c in range(NUM_CLASSES):
        idx = np.where(y.numpy() == c)[0]
        if len(idx) == 0:
            continue
        k = max(1, int(round(frac * len(idx))))
        keep.extend(rng.choice(idx, size=k, replace=False))
    keep = torch.tensor(sorted(keep))
    return x[keep], y[keep]


# train: one run
def train(args):
    import math
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = torch.load(FEATURES_FILE)
    x_tr, y_tr = take_fraction(*data["train"], args.train_frac, args.seed)
    x_va, y_va = data["val"]
    x_te, y_te = data["test"]

    entangle = not args.no_entangle
    model = build_head(args.head, args.qubits, args.layers, args.sim,
                       args.init, entangle)
    name = run_name(args.head, args.qubits, args.sim, args.seed,
                    args.init, args.train_frac, entangle)
    mem_before = peak_mb()

    batches_per_epoch = math.ceil(len(y_tr) / args.batch)
    epochs = max(args.epochs, math.ceil(args.min_steps / batches_per_epoch))
    check_every = max(1, epochs // 30)          # ~30 validation checks per run
    print(f"  {len(y_tr)} training images, {epochs} epochs")

    counts = torch.bincount(y_tr, minlength=NUM_CLASSES).float().clamp(min=1)
    weights = (counts.max() / counts).sqrt()
    loss_fn = nn.CrossEntropyLoss(weight=weights / weights.mean())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    epoch_times = []
    best_score, best_epoch, best_state = -1.0, 0, None
    for epoch in range(epochs):
        model.train()
        start = time.perf_counter()
        perm = torch.randperm(len(y_tr))
        total, batches = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
            total, batches = total + loss.item(), batches + 1
        sched.step()
        epoch_times.append(time.perf_counter() - start)

        if (epoch + 1) % check_every and epoch + 1 != epochs:
            continue
        # Check the validation set + remember the best version of the model.
        val_acc, val_macro = evaluate(model, x_va, y_va)
        score = (val_acc + val_macro) / 2
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  epoch {epoch + 1}/{epochs}  avg loss {total / batches:.3f}  "
              f"val acc {val_acc:.3f}  val macro {val_macro:.3f}  "
              f"({epoch_times[-1]:.1f} s)")

    # Test with the best version (chosen on validation).
    model.load_state_dict(best_state)
    print(f"  using epoch {best_epoch} (best on validation)")
    acc, macro = evaluate(model, x_te, y_te)
    with torch.no_grad():
        pred_te = model(x_te).argmax(dim=1)
    per_class_test = {str(c): round((pred_te[y_te == c] == c).float().mean().item(), 4)
                      for c in range(NUM_CLASSES) if (y_te == c).any()}

    # Latency: one image at a time, like an onboard camera would send them.
    model.eval()
    with torch.no_grad():
        for i in range(5):                      # warm-up
            model(x_te[i:i + 1])
        n = min(200, len(x_te))
        start = time.perf_counter()
        for i in range(n):
            model(x_te[i:i + 1])
        latency_ms = (time.perf_counter() - start) / n * 1000

    result = {
        "run": name,
        "head": args.head,
        "qubits": 0 if args.head == "classical" else args.qubits,
        "simulator": args.sim if args.head == "quantum" else "",
        "init": args.init if args.head == "quantum" else "",
        "entangled": entangle if args.head == "quantum" else "",
        "train_frac": args.train_frac,
        "train_images": len(y_tr),
        "seed": args.seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "test_accuracy": round(acc, 4),
        "macro_accuracy": round(macro, 4),
        "per_class_test": per_class_test,
        "trainable_params": count_params(model),
        "quantum_params": quantum_param_count(model),
        "train_s_per_epoch": round(float(np.mean(epoch_times)), 3),
        "latency_ms_per_image": round(latency_ms, 4),
        "peak_memory_mb": round(peak_mb(), 1),
        "training_memory_mb": round(peak_mb() - mem_before, 1),
    }
    print(json.dumps(result, indent=2))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
        json.dump(result, f)
    if args.save_model:
        torch.save({"state": model.state_dict(), "head": args.head,
                    "qubits": args.qubits, "layers": args.layers,
                    "sim": args.sim, "init": args.init, "entangle": entangle},
                   os.path.join(args.out_dir, f"{name}.pt"))
    return result


# faults: bit flips in the quantum layer vs in its classical replacement
FIELD_BITS = {                     # bit positions inside a 32-bit float
    "sign": [31],
    "exponent": list(range(23, 31)),
    "mantissa": list(range(0, 23)),
    "any": list(range(32)),
}


def core_params(model, head):
    """
    The part being compared:
      quantum    -> the rotation angles inside the quantum layer
      bottleneck -> the small classical layer that replaces it (weights+bias)
    Everything else in the two models is identical.
    """
    if head == "quantum":
        return [p for m in model.modules() if isinstance(m, qml.qnn.TorchLayer)
                for p in m.parameters()]
    return list(model[3].parameters())        # the Linear(n, n) in bottleneck_head


def flip_bit(param, index, bit):
    """Flip one bit of one number, as stored in 32-bit floating point."""
    flat = param.data.view(-1)
    value = np.array([flat[index].item()], dtype=np.float32)
    value.view(np.uint32)[0] ^= np.uint32(1 << bit)
    flat[index] = float(value[0])


def eval_faulty(model, x, y):
    """Accuracy, macro accuracy, and whether any output was NaN/Inf (a crash).
    Images whose outputs are NaN/Inf count as wrong."""
    model.eval()
    try:
        with torch.no_grad():
            logits = model(x)
        finite = torch.isfinite(logits).all(dim=1)
    except Exception:
        return 0.0, 0.0, True
    pred = logits.argmax(dim=1)
    pred[~finite] = -1
    acc = (pred == y).float().mean().item()
    per_class = [(pred[y == c] == c).float().mean().item()
                 for c in range(NUM_CLASSES) if (y == c).any()]
    return acc, float(np.mean(per_class)), bool((~finite).any())


def inject_campaign(model, head, x, y, trials, ks, seed):
    """Run all fault trials on one trained model. Returns one row per setting."""
    rng = np.random.default_rng(10_000 + seed)
    params = core_params(model, head)
    sizes = np.array([p.numel() for p in params])
    clean = {k: v.clone() for k, v in model.state_dict().items()}
    clean_acc, clean_macro, _ = eval_faulty(model, x, y)

    settings = [("one bit", 1, f) for f in ("sign", "exponent", "mantissa")]
    settings += [("random bits", k, "any") for k in ks]
    rows = []
    for kind, k, field in settings:
        acc_drop, macro_drop, crashes, harmful = [], [], 0, 0
        for _ in range(trials):
            for _ in range(k):
                which = rng.choice(len(params), p=sizes / sizes.sum())
                index = int(rng.integers(params[which].numel()))
                bit = int(rng.choice(FIELD_BITS[field]))
                flip_bit(params[which], index, bit)
            acc, macro, crashed = eval_faulty(model, x, y)
            model.load_state_dict(clean)           
            acc_drop.append(clean_acc - acc)
            macro_drop.append(clean_macro - macro)
            crashes += crashed
            harmful += crashed or (clean_acc - acc) > 0.01 or (clean_macro - macro) > 0.01
        rows.append({
            "kind": kind, "bits_flipped": k, "field": field, "trials": trials,
            "clean_accuracy": round(clean_acc, 4),
            "clean_macro": round(clean_macro, 4),
            "mean_acc_drop": round(float(np.mean(acc_drop)), 4),
            "mean_macro_drop": round(float(np.mean(macro_drop)), 4),
            "worst_macro_drop": round(float(np.max(macro_drop)), 4),
            "crash_rate": round(crashes / trials, 4),
            "harmful_rate": round(harmful / trials, 4),
        })
        print(f"    {kind:<12}{field:<9} k={k}  mean macro drop "
              f"{rows[-1]['mean_macro_drop']:.4f}  crash {rows[-1]['crash_rate']:.2f}  "
              f"harmful {rows[-1]['harmful_rate']:.2f}")
    return rows, int(sizes.sum())


def faults(args):
    data = torch.load(FEATURES_FILE)
    x_te, y_te = data["test"]
    os.makedirs(args.out_dir, exist_ok=True)

    for seed in args.seeds:
        for q in args.qubits:
            for head in ("bottleneck", "quantum"):
                name = run_name(head, q, "default", seed, args.init)
                result_path = os.path.join(args.out_dir, f"faults_{name}.json")
                if os.path.exists(result_path):
                    print(f"{name}: already done, skipping")
                    continue
                model_path = os.path.join(args.out_dir, f"{name}.pt")
                if not os.path.exists(model_path):
                    print(f"\n=== training {name} (saved for fault injection) ===")
                    cmd = [sys.executable, os.path.abspath(__file__), "train",
                           "--head", head, "--qubits", str(q), "--seed", str(seed),
                           "--init", args.init, "--epochs", str(args.epochs),
                           "--out-dir", args.out_dir, "--save-model"]
                    subprocess.run(cmd, check=True)
                saved = torch.load(model_path)
                model = build_head(head, q, saved["layers"], "default",
                                   saved["init"], saved["entangle"])
                model.load_state_dict(saved["state"])
                print(f"\n=== injecting faults into {name} ===")
                rows, n_core = inject_campaign(model, head, x_te, y_te,
                                               args.trials, args.ks, seed)
                for r in rows:
                    r.update({"head": head, "qubits": q, "seed": seed,
                              "core_params": n_core})
                with open(result_path, "w") as f:
                    json.dump(rows, f)
    summarize_faults(args)


def summarize_faults(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for p in glob.glob(os.path.join(args.out_dir, "faults_*.json"))
            for r in json.load(open(p))]
    if not rows:
        print("No fault results yet.")
        return
    keys = ["mean_acc_drop", "mean_macro_drop", "worst_macro_drop",
            "crash_rate", "harmful_rate", "clean_macro", "core_params"]
    groups = {}
    for r in rows:
        groups.setdefault((r["qubits"], r["kind"], r["field"], r["bits_flipped"],
                           r["head"]), []).append(r)
    summary = []
    for (q, kind, field, k, head), rs in sorted(groups.items()):
        row = {"qubits": q, "kind": kind, "field": field, "bits_flipped": k,
               "head": head, "seeds": len(rs)}
        for m in keys:
            vals = [r[m] for r in rs]
            row[m + "_mean"] = round(float(np.mean(vals)), 4)
            row[m + "_std"] = round(float(np.std(vals)), 4)
        summary.append(row)
    with open("faults_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\n{'qubits':>6} {'faults':<22}{'part hit':<26}{'macro drop':>16}"
          f"{'worst':>8}{'crash':>7}{'harmful':>9}")
    for r in summary:
        part = ("quantum angles" if r["head"] == "quantum" else "classical replacement")
        part += f" ({r['core_params_mean']:.0f})"
        what = (f"1 {r['field']} bit" if r["kind"] == "one bit"
                else f"{r['bits_flipped']} random bit(s)")
        print(f"{r['qubits']:>6} {what:<22}{part:<26}"
              f"{r['mean_macro_drop_mean']:>9.4f}±{r['mean_macro_drop_std']:.3f}"
              f"{r['worst_macro_drop_mean']:>8.3f}{r['crash_rate_mean']:>7.2f}"
              f"{r['harmful_rate_mean']:>9.2f}")
    print("(numbers in brackets: how many stored numbers the faults could hit;"
          " averages over seeds)")

    qs = sorted({r["qubits"] for r in summary})
    fig, axes = plt.subplots(len(qs), 3, figsize=(15, 4 * len(qs)), squeeze=False)
    names = {"quantum": "quantum layer angles", "bottleneck": "classical replacement"}
    for row_axes, q in zip(axes, qs):
        for head, style in [("quantum", "o-"), ("bottleneck", "s--")]:
            rs = sorted([r for r in summary if r["qubits"] == q and r["head"] == head
                         and r["kind"] == "random bits"], key=lambda r: r["bits_flipped"])
            if not rs:
                continue
            ks = [r["bits_flipped"] for r in rs]
            row_axes[0].errorbar(ks, [r["mean_macro_drop_mean"] for r in rs],
                                 yerr=[r["mean_macro_drop_std"] for r in rs],
                                 fmt=style, capsize=4, label=names[head])
            row_axes[1].errorbar(ks, [r["harmful_rate_mean"] for r in rs],
                                 yerr=[r["harmful_rate_std"] for r in rs],
                                 fmt=style, capsize=4, label=names[head])
        fields = ["sign", "exponent", "mantissa"]
        width = 0.38
        for j, (head, hatch) in enumerate([("quantum", ""), ("bottleneck", "//")]):
            vals = []
            for fld in fields:
                r = [r for r in summary if r["qubits"] == q and r["head"] == head
                     and r["kind"] == "one bit" and r["field"] == fld]
                vals.append(r[0]["mean_macro_drop_mean"] if r else 0)
            row_axes[2].bar(np.arange(3) + (j - 0.5) * width, vals, width,
                            hatch=hatch, label=names[head])
        row_axes[2].set_xticks(range(3))
        row_axes[2].set_xticklabels(fields)
        for ax, t in zip(row_axes, ["Mean macro-accuracy drop",
                                    "Share of trials that hurt (or crashed)",
                                    "One bit flip: mean drop by bit field"]):
            ax.set_title(f"{q} qubits: {t}")
            ax.legend(fontsize=8)
        for ax in row_axes[:2]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(args.ks)
            ax.set_xticklabels([str(k) for k in args.ks])
            ax.set_xlabel("Bits flipped per trial")
    fig.tight_layout()
    fig.savefig("fig_faults.png", dpi=150)
    print("\nSaved faults_summary.csv, fig_faults.png")


# shots: what if the quantum layer ran on a real quantum chip

def shots(args):
    data = torch.load(FEATURES_FILE)
    x_te, y_te = data["test"]
    os.makedirs(args.out_dir, exist_ok=True)
    entangle = not args.no_entangle
    for seed in args.seeds:
        name = run_name("quantum", args.qubits, "default", seed, args.init,
                        1.0, entangle)
        result_path = os.path.join(args.out_dir, f"shots_{name}.json")
        if os.path.exists(result_path):
            print(f"{name}: already done, skipping")
            continue
        model_path = os.path.join(args.out_dir, f"{name}.pt")
        if not os.path.exists(model_path):
            print(f"\n=== training {name} (exact, saved for the shots test) ===")
            cmd = [sys.executable, os.path.abspath(__file__), "train",
                   "--head", "quantum", "--qubits", str(args.qubits),
                   "--seed", str(seed), "--init", args.init,
                   "--epochs", str(args.epochs), "--out-dir", args.out_dir,
                   "--save-model"]
            if not entangle:
                cmd.append("--no-entangle")
            subprocess.run(cmd, check=True)
        saved = torch.load(model_path)

        def load(n_shots, shot_seed=None):
            m = quantum_head(args.qubits, saved["layers"], "default", saved["init"],
                             saved["entangle"], n_shots, shot_seed)
            m.load_state_dict(saved["state"])
            m.eval()
            return m

        def predict(m):
            start = time.perf_counter()
            with torch.no_grad():
                pred = torch.cat([m(x_te[i:i + 256]).argmax(dim=1)
                                  for i in range(0, len(x_te), 256)])
            return pred, (time.perf_counter() - start) / len(x_te) * 1000

        def scores(pred):
            acc = (pred == y_te).float().mean().item()
            per = [(pred[y_te == c] == c).float().mean().item()
                   for c in range(NUM_CLASSES) if (y_te == c).any()]
            return acc, float(np.mean(per))

        print(f"\n=== {name}: testing with shots ===")
        exact_pred, exact_ms = predict(load(None))
        exact_acc, exact_macro = scores(exact_pred)
        print(f"  exact      acc {exact_acc:.3f}  macro {exact_macro:.3f}  "
              f"({exact_ms:.2f} ms/image on the simulator)")
        rows = [{"shots": 0, "repeat": 0, "test_accuracy": exact_acc,
                 "macro_accuracy": exact_macro, "same_as_exact": 1.0,
                 "sim_ms_per_image": exact_ms}]
        for n_shots in args.shots:
            for rep in range(args.repeats):
                pred, ms = predict(load(n_shots, shot_seed=1000 * seed + rep))
                acc, macro = scores(pred)
                same = (pred == exact_pred).float().mean().item()
                rows.append({"shots": n_shots, "repeat": rep, "test_accuracy": acc,
                             "macro_accuracy": macro, "same_as_exact": same,
                             "sim_ms_per_image": ms})
                print(f"  {n_shots:>6} shots (repeat {rep})  acc {acc:.3f}  "
                      f"macro {macro:.3f}  same answer as exact {same:.1%}  "
                      f"({ms:.2f} ms/image)")
        for r in rows:
            r.update({"qubits": args.qubits, "seed": seed, "run": name})
        with open(result_path, "w") as f:
            json.dump(rows, f)
    summarize_shots(args)


def summarize_shots(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for p in glob.glob(os.path.join(args.out_dir, "shots_*.json"))
            for r in json.load(open(p))]
    if not rows:
        print("No shots results yet.")
        return
    summary = []
    for q in sorted({r["qubits"] for r in rows}):
        for s in sorted({r["shots"] for r in rows if r["qubits"] == q}):
            rs = [r for r in rows if r["qubits"] == q and r["shots"] == s]
            row = {"qubits": q, "shots": s if s else "exact",
                   "seeds": len({r["seed"] for r in rs}), "tests": len(rs)}
            for m in ["test_accuracy", "macro_accuracy", "same_as_exact",
                      "sim_ms_per_image"]:
                vals = [r[m] for r in rs]
                row[m + "_mean"] = round(float(np.mean(vals)), 4)
                row[m + "_std"] = round(float(np.std(vals)), 4)
            # Rough time on a real chip: shots x time per shot (an assumption, set with --us-per-shot; cite the hardware number you use).
            row["est_chip_ms_per_image"] = (round(s * args.us_per_shot / 1000, 2)
                                            if s else "")
            summary.append(row)
    with open("shots_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\n{'qubits':>6}{'shots':>8}{'tests':>6}{'acc':>14}{'macro acc':>15}"
          f"{'same as exact':>15}{'est. chip ms/image':>20}")
    for r in summary:
        print(f"{r['qubits']:>6}{str(r['shots']):>8}{r['tests']:>6}"
              f"{r['test_accuracy_mean']:>8.3f}±{r['test_accuracy_std']:.3f}"
              f"{r['macro_accuracy_mean']:>9.3f}±{r['macro_accuracy_std']:.3f}"
              f"{r['same_as_exact_mean']:>14.1%}"
              f"{str(r['est_chip_ms_per_image']):>20}")
    print(f"(same as exact: share of test images that get the same answer as the "
          f"exact simulator. Chip time assumes {args.us_per_shot:g} microseconds "
          f"per shot, set with --us-per-shot.)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for q in sorted({r["qubits"] for r in summary}):
        exact = [r for r in summary if r["qubits"] == q and r["shots"] == "exact"][0]
        rs = [r for r in summary if r["qubits"] == q and r["shots"] != "exact"]
        xs = [r["shots"] for r in rs]
        axes[0].errorbar(xs, [r["macro_accuracy_mean"] for r in rs],
                         yerr=[r["macro_accuracy_std"] for r in rs], fmt="o-",
                         capsize=4, label=f"{q} qubits, with shots")
        axes[0].axhline(exact["macro_accuracy_mean"], ls="--", color="gray",
                        label=f"{q} qubits, exact")
        axes[1].errorbar(xs, [r["same_as_exact_mean"] * 100 for r in rs],
                         yerr=[r["same_as_exact_std"] * 100 for r in rs], fmt="o-",
                         capsize=4, label=f"{q} qubits")
    axes[0].set_title("Macro accuracy vs shots per image")
    axes[0].set_ylabel("Macro accuracy (test)")
    axes[1].set_title("Test images with the same answer as exact")
    axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Shots per image (repeated measurements)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("fig_shots.png", dpi=150)
    print("\nSaved shots_summary.csv, fig_shots.png")


# sweep / datasweep: many runs (each in its own process, so memory is fair)
def run_jobs(jobs, args):
    """jobs: list of (head, qubits, seed, train_frac)."""
    for i, (head, q, seed, frac) in enumerate(jobs, 1):
        entangle = not (args.no_entangle and head == "quantum")
        name = run_name(head, q, args.sim, seed, args.init, frac, entangle)
        if os.path.exists(os.path.join(RUNS_DIR, f"{name}.json")):
            print(f"[{i}/{len(jobs)}] {name}: already done, skipping")
            continue
        print(f"\n[{i}/{len(jobs)}] === {name} ===")
        cmd = [sys.executable, os.path.abspath(__file__), "train",
               "--head", head, "--qubits", str(max(q, 1)), "--seed", str(seed),
               "--epochs", str(args.epochs), "--layers", str(args.layers),
               "--sim", args.sim, "--init", args.init,
               "--train-frac", str(frac), "--min-steps", str(args.min_steps)]
        if not entangle:
            cmd.append("--no-entangle")
        subprocess.run(cmd, check=True)


def sweep(args):
    jobs = []
    for seed in args.seeds:
        if not args.quantum_only:
            jobs.append(("classical", 0, seed, 1.0))
        for q in args.qubits:
            if not args.quantum_only:
                jobs.append(("bottleneck", q, seed, 1.0))
            jobs.append(("quantum", q, seed, 1.0))
    run_jobs(jobs, args)
    print("\nAll runs done. Now run:  python qlayer_hirise.py summarize")


def datasweep(args):
    jobs = []
    for seed in args.seeds:
        for frac in args.fracs:
            jobs.append(("classical", 0, seed, frac))
            for q in args.qubits:
                jobs.append(("bottleneck", q, seed, frac))
                jobs.append(("quantum", q, seed, frac))
    run_jobs(jobs, args)
    print("\nAll runs done. Now run:  python qlayer_hirise.py summarize")


# probe: cost of the quantum layer alone, for larger qubit counts
def estimated_backprop_gb(n_qubits, n_layers, batch):
    """Rough memory for backprop on the basic simulator: one stored state per
    gate per image. Used only to skip sizes that would exhaust the machine."""
    gates = n_layers * (2 * n_qubits - 1) + n_qubits
    return batch * 16 * (2 ** n_qubits) * gates / 1e9


def probe_one(args):
    torch.manual_seed(0)
    layer = quantum_layer(args.qubits, args.layers, args.sim)
    mem_before = peak_mb()
    x_batch = torch.rand(args.batch, args.qubits) * np.pi - np.pi / 2
    x_one = x_batch[:1]

    # One training step = forward + backward on a batch.
    def step():
        layer.zero_grad()
        layer(x_batch).sum().backward()

    step()                                     # warm-up
    t = time.perf_counter()
    for _ in range(args.reps):
        step()
    step_s = (time.perf_counter() - t) / args.reps

    with torch.no_grad():
        layer(x_one)                           # warm-up
        t = time.perf_counter()
        for _ in range(args.reps * 5):
            layer(x_one)
        latency_ms = (time.perf_counter() - t) / (args.reps * 5) * 1000

    result = {
        "qubits": args.qubits,
        "simulator": args.sim,
        "batch": args.batch,
        "train_step_s": round(step_s, 5),
        "latency_ms_per_image": round(latency_ms, 4),
        "peak_memory_mb": round(peak_mb(), 1),
        "quantum_memory_mb": round(peak_mb() - mem_before, 1),
        "statevector_mb": (2 ** args.qubits) * 16 / 1e6,
    }
    print(json.dumps(result))
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(os.path.join(RUNS_DIR, f"probe_{args.sim}_{args.qubits}q.json"), "w") as f:
        json.dump(result, f)


def probe(args):
    for sim in args.sims:
        for q in args.qubits:
            out = os.path.join(RUNS_DIR, f"probe_{sim}_{q}q.json")
            if os.path.exists(out):
                print(f"{sim} {q} qubits: already done, skipping")
                continue
            if sim == "default":
                gb = estimated_backprop_gb(q, args.layers, args.batch)
                if gb > args.max_gb:
                    print(f"{sim} {q} qubits: skipped, would need about "
                          f"{gb:.0f} GB (limit --max-gb {args.max_gb})")
                    continue
            print(f"{sim} {q} qubits ...", flush=True)
            cmd = [sys.executable, os.path.abspath(__file__), "probe_one",
                   "--qubits", str(q), "--sim", sim, "--layers", str(args.layers),
                   "--batch", str(args.batch), "--reps", str(args.reps)]
            try:
                subprocess.run(cmd, check=True, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                print(f"  stopped after {args.timeout} s; larger sizes skipped")
                break
    print("\nNow run:  python qlayer_hirise.py summarize")


# summarize: tables and figures

def label_of(head, init):
    if head == "quantum":
        lab = "quantum, small start angles" if init.startswith("small") else "quantum, random start angles"
        return lab + (", NO entanglement" if init.endswith("noent") else "")
    if head == "bottleneck":
        return "classical bottleneck (control)"
    return "classical (1280 -> 8)"


def summarize(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [json.load(open(p)) for p in sorted(glob.glob(f"{RUNS_DIR}/*.json"))
            if not os.path.basename(p).startswith("probe_")]
    probes = [json.load(open(p)) for p in glob.glob(f"{RUNS_DIR}/probe_*.json")]
    for r in runs:                      # older runs lack these fields
        r.setdefault("init", "uniform" if r["head"] == "quantum" else "")
        r.setdefault("train_frac", 1.0)
        if r["head"] == "quantum" and r.get("entangled", True) is False:
            r["init"] = r["init"] + "_noent"   # shown as its own variant

    metrics = ["test_accuracy", "macro_accuracy", "trainable_params",
               "quantum_params", "train_s_per_epoch", "latency_ms_per_image",
               "training_memory_mb"]
    summary = []
    if runs:
        fields = sorted({k for r in runs for k in r})
        with open("results_all.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(runs)

        groups = {}
        for r in runs:
            key = (r["head"], r["qubits"], r["simulator"], r["init"], r["train_frac"])
            groups.setdefault(key, []).append(r)
        for (head, q, sim, init, frac), rs in sorted(
                groups.items(), key=lambda k: (k[0][4], k[0][1], k[0][0], k[0][3])):
            row = {"head": head, "qubits": q, "simulator": sim, "init": init,
                   "train_frac": frac, "seeds": len(rs),
                   "collapsed_runs": sum(abs(r["macro_accuracy"] - 1 / NUM_CLASSES) < 1e-3
                                         for r in rs)}
            for m in metrics:
                vals = [r[m] for r in rs if m in r]
                row[m + "_mean"] = round(float(np.mean(vals)), 4) if vals else ""
                row[m + "_std"] = round(float(np.std(vals)), 4) if vals else ""
            summary.append(row)
        with open("results_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)

        print(f"\n{'data':>6} {'head':<11}{'variant':<13}{'qubits':>6}{'seeds':>6}"
              f"{'stuck':>6}{'acc':>14}{'macro acc':>15}{'s/epoch':>9}{'ms/image':>9}")
        for r in summary:
            print(f"{r['train_frac']:>6g} {r['head']:<11}{r['init']:<13}{r['qubits']:>6}"
                  f"{r['seeds']:>6}{r['collapsed_runs']:>6}"
                  f"{r['test_accuracy_mean']:>8.3f}±{r['test_accuracy_std']:.3f}"
                  f"{r['macro_accuracy_mean']:>9.3f}±{r['macro_accuracy_std']:.3f}"
                  f"{r['train_s_per_epoch_mean']:>9.2f}"
                  f"{r['latency_ms_per_image_mean']:>9.3f}")
        print("(stuck = runs that only ever predicted one class)")

        # Per-class test accuracy (runs that recorded it), all training data
        pc_groups = {}
        for r in runs:
            if "per_class_test" in r and r["train_frac"] == 1.0:
                pc_groups.setdefault((r["head"], r["init"], r["qubits"]), []).append(r)
        if pc_groups:
            test_counts = {}
            if os.path.exists(FEATURES_FILE):
                y_test = torch.load(FEATURES_FILE)["test"][1]
                test_counts = {str(c): int((y_test == c).sum()) for c in range(NUM_CLASSES)}
            cls = [str(c) for c in range(NUM_CLASSES)]
            print("\nPer-class test accuracy (mean over runs that recorded it)")
            print(f"{'head':<11}{'variant':<13}{'qubits':>6}{'runs':>5} " +
                  "".join(f"{'c' + c:>7}" for c in cls))
            if test_counts:
                print(f"{'test images per class':<35} " +
                      "".join(f"{test_counts[c]:>7}" for c in cls))
            pc_rows = []
            for (head, init, q), rs in sorted(pc_groups.items(), key=lambda k: (k[0][2], k[0][0], k[0][1])):
                means = {c: float(np.mean([r["per_class_test"][c] for r in rs
                                           if c in r["per_class_test"]]))
                         for c in cls if any(c in r["per_class_test"] for r in rs)}
                print(f"{head:<11}{init:<13}{q:>6}{len(rs):>5} " +
                      "".join(f"{means.get(c, float('nan')):>7.2f}" for c in cls))
                pc_rows.append({"head": head, "variant": init, "qubits": q,
                                "runs": len(rs), **{f"class_{c}": round(v, 4)
                                                    for c, v in means.items()}})
            with open("per_class_summary.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(pc_rows[0].keys()))
                w.writeheader()
                w.writerows(pc_rows)

        # Figure 1: accuracy vs qubits (full training data only)
        full = [r for r in summary if r["train_frac"] == 1.0]
        qticks = sorted({r["qubits"] for r in full if r["qubits"] > 0})
        if qticks:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for ax, m, title in [(axes[0], "macro_accuracy", "Macro accuracy"),
                                 (axes[1], "test_accuracy", "Test accuracy")]:
                for head, init, style in [("quantum", "uniform", "o-"),
                                          ("quantum", "small", "^-"),
                                          ("quantum", "small_noent", "D-."),
                                          ("bottleneck", "", "s--")]:
                    rows = [r for r in full if r["head"] == head and r["init"] == init]
                    if rows:
                        ax.errorbar([r["qubits"] for r in rows],
                                    [r[m + "_mean"] for r in rows],
                                    yerr=[r[m + "_std"] for r in rows],
                                    fmt=style, capsize=4, label=label_of(head, init))
                base = [r for r in full if r["head"] == "classical"]
                if base:
                    mu, sd = base[0][m + "_mean"], base[0][m + "_std"]
                    ax.axhline(mu, color="gray", ls=":", label=label_of("classical", ""))
                    ax.axhspan(mu - sd, mu + sd, color="gray", alpha=0.15)
                ax.set_xlabel("Qubits (= width of the squeeze)")
                ax.set_xticks(qticks)
                ax.set_title(title)
            axes[0].legend(fontsize=8)
            fig.suptitle("All training data. Error bars: spread over seeds")
            fig.tight_layout()
            fig.savefig("fig_accuracy.png", dpi=150)

        # Figure 3: accuracy vs amount of training data
        fracs = sorted({r["train_frac"] for r in summary})
        if len(fracs) > 1:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            series = sorted({(r["head"], r["init"], r["qubits"]) for r in summary
                             if r["train_frac"] < 1.0})
            for ax, m, title in [(axes[0], "macro_accuracy", "Macro accuracy"),
                                 (axes[1], "test_accuracy", "Test accuracy")]:
                for head, init, q in series:
                    rows = sorted([r for r in summary if r["head"] == head
                                   and r["init"] == init and r["qubits"] == q],
                                  key=lambda r: r["train_frac"])
                    style = {"quantum": "o-", "bottleneck": "s--"}.get(head, "x:")
                    lab = label_of(head, init) + (f", {q}" if q else "")
                    ax.errorbar([r["train_frac"] * 100 for r in rows],
                                [r[m + "_mean"] for r in rows],
                                yerr=[r[m + "_std"] for r in rows],
                                fmt=style, capsize=4, label=lab)
                ax.set_xscale("log")
                ax.set_xticks([f * 100 for f in fracs])
                ax.set_xticklabels([f"{f * 100:g}%" for f in fracs])
                ax.set_xlabel("Share of training images used")
                ax.set_title(title)
            axes[0].legend(fontsize=8)
            fig.suptitle("Same full test set for every point. Error bars: spread over seeds")
            fig.tight_layout()
            fig.savefig("fig_datasize.png", dpi=150)
        print("\nSaved results_all.csv, results_summary.csv and figures")

    if probes:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for sim, style in [("default", "o-"), ("lightning", "s-")]:
            rows = sorted([p for p in probes if p["simulator"] == sim],
                          key=lambda p: p["qubits"])
            if not rows:
                continue
            q = [p["qubits"] for p in rows]
            axes[0].plot(q, [p["train_step_s"] for p in rows], style, label=sim)
            axes[1].plot(q, [p["latency_ms_per_image"] for p in rows], style, label=sim)
            axes[2].plot(q, [max(p["quantum_memory_mb"], 0.1) for p in rows],
                         style, label=sim)
        allq = sorted({p["qubits"] for p in probes})
        axes[2].plot(allq, [(2 ** q) * 16 / 1e6 for q in allq], "k:",
                     label="one quantum state (2^n x 16 bytes)")
        titles = ["One training step (s, batch %d)" % probes[0]["batch"],
                  "Classify one image (ms)", "Extra memory (MB)"]
        for ax, t in zip(axes, titles):
            ax.set_yscale("log")
            ax.set_xlabel("Qubits")
            ax.set_xticks(allq)
            ax.set_title(t)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig("fig_cost.png", dpi=150)
        with open("probe_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(probes[0].keys()))
            w.writeheader()
            w.writerows(sorted(probes, key=lambda p: (p["simulator"], p["qubits"])))
        print("Saved probe_results.csv, fig_cost.png")


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)

    e = sub.add_parser("extract")
    e.add_argument("--images", help="folder with the HiRISE .jpg images")
    e.add_argument("--labels", help="HiRISE label file (filename class)")
    e.add_argument("--fake", action="store_true")
    e.add_argument("--group-by", choices=["crop", "photo"], default="crop",
                   help="keep each original crop (default) or each whole "
                        "orbital photo in one split")

    def common(sp):
        sp.add_argument("--layers", type=int, default=4,
                        help="rounds of trainable rotations in the quantum layer")
        sp.add_argument("--sim", choices=list(SIMULATORS), default="default")
        sp.add_argument("--init", choices=["uniform", "small"], default="uniform",
                        help="starting angles of the quantum layer")
        sp.add_argument("--no-entangle", action="store_true",
                        help="remove the CNOT gates from the quantum layer")
        sp.add_argument("--epochs", type=int, default=30)
        sp.add_argument("--min-steps", type=int, default=1000,
                        help="train for at least this many updates (small data)")

    t = sub.add_parser("train")
    common(t)
    t.add_argument("--head", choices=["classical", "bottleneck", "quantum"],
                   default="quantum")
    t.add_argument("--qubits", type=int, default=4)
    t.add_argument("--train-frac", type=float, default=1.0)
    t.add_argument("--lr", type=float, default=0.01)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out-dir", default=RUNS_DIR)
    t.add_argument("--save-model", action="store_true",
                   help="also save the trained weights (.pt)")

    fa = sub.add_parser("faults")
    fa.add_argument("--qubits", type=int, nargs="+", default=[8])
    fa.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    fa.add_argument("--init", choices=["uniform", "small"], default="small")
    fa.add_argument("--epochs", type=int, default=30)
    fa.add_argument("--trials", type=int, default=100,
                    help="fault trials per setting")
    fa.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8],
                    help="numbers of random bits flipped per trial")
    fa.add_argument("--out-dir", default="fault_runs")

    sh = sub.add_parser("shots")
    sh.add_argument("--qubits", type=int, default=10)
    sh.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sh.add_argument("--init", choices=["uniform", "small"], default="small")
    sh.add_argument("--no-entangle", action="store_true",
                    help="use the quantum layer without CNOT gates")
    sh.add_argument("--epochs", type=int, default=30)
    sh.add_argument("--shots", type=int, nargs="+", default=[10, 100, 1000, 10000],
                    help="shots per image to test")
    sh.add_argument("--repeats", type=int, default=3,
                    help="test each shot count this many times (shots are random)")
    sh.add_argument("--us-per-shot", type=float, default=250.0,
                    help="assumed time of one shot on a real chip, in microseconds")
    sh.add_argument("--out-dir", default="shot_runs")

    s = sub.add_parser("sweep")
    common(s)
    s.add_argument("--qubits", type=int, nargs="+", default=[4, 6, 8, 10])
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--quantum-only", action="store_true",
                   help="skip classical and bottleneck runs (e.g. already done)")

    d = sub.add_parser("datasweep")
    common(d)
    d.add_argument("--qubits", type=int, nargs="+", default=[8])
    d.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    d.add_argument("--fracs", type=float, nargs="+",
                   default=[0.01, 0.05, 0.1, 0.25, 1.0])

    pr = sub.add_parser("probe")
    pr.add_argument("--qubits", type=int, nargs="+",
                    default=[4, 6, 8, 10, 12, 14, 16])
    pr.add_argument("--sims", nargs="+", choices=list(SIMULATORS),
                    default=["default", "lightning"])
    pr.add_argument("--layers", type=int, default=4)
    pr.add_argument("--batch", type=int, default=32)
    pr.add_argument("--reps", type=int, default=3)
    pr.add_argument("--max-gb", type=float, default=8.0,
                    help="skip sizes whose estimated memory is above this")
    pr.add_argument("--timeout", type=int, default=1200,
                    help="seconds allowed per size before stopping")

    po = sub.add_parser("probe_one")          # used internally by `probe`
    po.add_argument("--qubits", type=int, required=True)
    po.add_argument("--sim", choices=list(SIMULATORS), default="default")
    po.add_argument("--layers", type=int, default=4)
    po.add_argument("--batch", type=int, default=32)
    po.add_argument("--reps", type=int, default=3)

    sub.add_parser("summarize")

    args = p.parse_args()
    {"extract": extract, "train": train, "sweep": sweep, "datasweep": datasweep,
     "probe": probe, "probe_one": probe_one, "summarize": summarize,
     "faults": faults, "shots": shots}[args.step](args)


if __name__ == "__main__":
    main()