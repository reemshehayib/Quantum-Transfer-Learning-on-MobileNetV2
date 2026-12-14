import argparse
import os
import random
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

CLASS_NAMES = ["other", "crater", "dark dune", "slope streak",
               "bright dune", "impact ejecta", "swiss cheese", "spider"]
AUGMENT_SUFFIXES = ("-r90", "-r180", "-r270", "-fh", "-fv", "-brt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="folder with the HiRISE .jpg files")
    p.add_argument("--labels", required=True, help="label file: '<filename> <class>' per line")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="examples")
    args = p.parse_args()

    by_class = {c: [] for c in range(len(CLASS_NAMES))}
    with open(args.labels) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            name, c = parts[0], int(parts[1])
            stem = os.path.splitext(name)[0]
            if stem.endswith(AUGMENT_SUFFIXES):          # keep originals only
                continue
            if os.path.exists(os.path.join(args.images, name)) and c in by_class:
                by_class[c].append(name)

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    for c, ax in zip(range(len(CLASS_NAMES)), axes.flat):
        ax.axis("off")
        if not by_class[c]:
            ax.set_title(f"{CLASS_NAMES[c]}\n(no image found)")
            print(f"class {c} ({CLASS_NAMES[c]}): no original image found")
            continue
        name = rng.choice(by_class[c])
        src = os.path.join(args.images, name)
        dst = os.path.join(args.out, CLASS_NAMES[c].replace(" ", "_") + ".jpg")
        shutil.copy(src, dst)
        ax.imshow(Image.open(src).convert("L"), cmap="gray")
        ax.set_title(CLASS_NAMES[c], fontsize=14)
        print(f"class {c} ({CLASS_NAMES[c]}): {name} -> {dst}")
    fig.tight_layout()
    fig.savefig("examples_grid.png", dpi=150)
    print("\nSaved examples_grid.png and the folder", args.out)


if __name__ == "__main__":
    main()