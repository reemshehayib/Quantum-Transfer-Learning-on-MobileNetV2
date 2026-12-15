# Quantum Transfer Learning on MobileNetV2

Does a quantum layer improve a Mars image classifier? 

This project is part of my Exotic Computing class by Prof. Peter Kogge at Univ. of Notre Dame. The course follows the teachinfs of *Zen of Exotic Computing* (Prof. Peter Kogge).

The project aims to replace the last layer of a frozen MobileNetV2 with a small simulated quantum circuit (quantum transfer learning, [Mari et al., 2020](https://arxiv.org/abs/1912.08278)) and tests it on NASA's HiRISE Mars orbital images, 8 landform classes.

**Short answer:** the quantum layer matches a classical layer of the same width but never clearly beats it, and it is far more expensive to simulate. The limit is the one-number-per-qubit input and the classical cost of simulation, not the quantum model.

All circuits run in simulation with [PennyLane](https://pennylane.ai); no quantum hardware was used.

![One example image per class](examples_grid.png)
 
## Setup
 
```
HiRISE image -> MobileNetV2 (frozen, ImageNet weights) -> 1,280 features -> one of three last layers -> 8 classes
```
 
| Last layer | Structure | Role |
|---|---|---|
| Classical | 1,280 -> 8 | Baseline, sees every feature |
| Classical control | 1,280 -> n -> small classical layer -> 8 | Fair control: identical to quantum except no qubits |
| Quantum | 1,280 -> n -> n-qubit circuit -> 8 | Tested, n = 6, 8 or 10 |
 
The circuit loads each number as one qubit's rotation angle, applies 4 rounds of CNOT gates and trainable rotations, and reads one value per qubit (between -1 and +1). A classical layer turns those values into the 8 class scores.
 
**A fair test.** The 7,495 images are crops of 171 orbital photos. To test on unseen terrain, each orbital photo goes wholly into one split: train 4,965 / validation 697 / test 1,833 images. The best epoch is chosen on validation, and the test set is used once. The main metric is **macro accuracy**, the average over the 8 classes, so rare classes count as much as common ones (always guessing "other", 86% of test images, scores 0.125).
 
**About the absolute numbers.** This study compares last layers, so the MobileNetV2 backbone is kept frozen with its ImageNet weights (no fine-tuning on Mars images), and the rarest classes have only a handful of examples. Absolute accuracy is therefore modest and well below what a fine-tuned model reaches; what matters here is the comparison, since every last layer sees the same features and the same test set.
 
## Results
 
### Accuracy
 
![Macro accuracy vs width](figures/fig1_accuracy.png)
 
| Width | Quantum, with CNOTs | Quantum, no CNOTs | Classical control |
|---|---|---|---|
| 6 | 0.364 ± 0.025 | 0.337 ± 0.032 | 0.360 ± 0.025 |
| 8 | 0.394 ± 0.004 | 0.363 ± 0.040 | 0.415 ± 0.014 |
| 10 | 0.389 ± 0.015 | **0.409 ± 0.027** (10 runs) | **0.381 ± 0.028** (10 runs) |
 
Plain classical layer, no squeeze: **0.432 ± 0.034** (10 runs). Mean ± std; 3 runs unless noted. Plain accuracy is 0.79-0.85 for every model. No run collapsed to a single class.
 
- At every width the quantum layer is within noise of the classical control, and no squeezed model reaches the plain classical layer.
- Removing the CNOT gates (the entanglement) changes nothing consistent, and makes the layer about 35% faster.
 
### What the average hides
 
![Per-class accuracy at width 10](figures/fig2_per_class.png)
 
The 10-qubit quantum lead over the control comes almost entirely from dark dune, a class with only 10 test images (0.39 vs 0.16, about 2 images). Impact ejecta (7 training images), swiss cheese and spider are barely learned by any model.
 
| Class (test images) | Plain classical | Control, 10 | Quantum, 10, no CNOTs |
|---|---|---|---|
| Other (1,571) | 0.92 | 0.91 | 0.89 |
| Crater (91) | 0.76 | 0.77 | 0.78 |
| Dark dune (10) | 0.24 | 0.16 | 0.39 |
| Slope streak (39) | 0.68 | 0.68 | 0.70 |
| Bright dune (27) | 0.57 | 0.42 | 0.43 |
| Impact ejecta (6) | 0.17 | 0.02 | 0.00 |
| Swiss cheese (81) | 0.11 | 0.14 | 0.07 |
| Spider (8) | 0.00 | 0.00 | 0.00 |
 
Mean of 7 runs.
 
### Cost of simulation
 
![Simulator memory and time vs qubits](figures/fig3_cost.png)
 
The quantum layer alone, 4 rounds, batch of 32. `default.qubit` (Python) trains by backpropagation and stores every intermediate state; `lightning.qubit` (C++) uses the adjoint method and recomputes instead.
 
| Qubits | Extra memory, default | Extra memory, lightning | Training step, default | Training step, lightning |
|---|---|---|---|---|
| 4 | 12.8 MB | 9.8 MB | 0.006 s | 0.053 s |
| 8 | 27.9 MB | 11.2 MB | 0.016 s | 0.099 s |
| 10 | 98.2 MB | 12.8 MB | 0.044 s | 0.137 s |
| 12 | 507.6 MB | 14.0 MB | 0.202 s | 0.192 s |
| 14 | 1,341.8 MB | 19.9 MB | 0.336 s | 0.333 s |
| 16 | 4,651.8 MB | 44.0 MB | 2.022 s | 0.983 s |
 
A 16-qubit state is only 1 MB, yet training it needs 4.6 GB with backpropagation, 106x more than the adjoint method. Training speed crosses over at 12-14 qubits. Per image, the quantum layer takes 3.6-8.6 ms against 0.023 ms for the classical layer (155-375x slower).
 
### Shots: reading the qubits like a real chip
 
![Accuracy vs shots](figures/fig4_shots.png)
 
A real chip estimates each qubit's value by repeating the circuit ("shots"). Testing the trained 10-qubit models this way, 10 shots per image keep 99.79% of answers identical to the exact simulator (macro 0.415 vs 0.417; 99.97-99.99% from 100 shots up). After training, the qubit outputs sit close to -1 or +1, which is why so few shots are needed. Measurement noise only; gate errors were not simulated.
 
## Conclusion
 
1. **A fair test** of quantum transfer learning on space imagery: matched classical control, unseen Mars scenes, repeated runs, per-class results.
2. **Accuracy:** the quantum layer ties a classical layer of the same width; entanglement is not what makes it work. The limit is the one-number-per-qubit input, which forces 1,280 features down to a few.
3. **Cost:** time, memory and the simulator crossover measured end to end, plus the shots a real chip would need.
4. **Evaluation:** a test set of unseen orbital photos and per-class results, so a small average gain can be traced to the images behind it.
 
## Repository contents
 
| Path | What it is |
|---|---|
| `qlayer_hirise.py` | Everything: `extract` features, `train`, `sweep`, `probe` simulator cost, `shots`, `faults`, `summarize` |
| `make_figures.py` | The four figures in `figures/` (PNG and PDF) |
| `make_examples.py` | One example image per class (`examples/`, `examples_grid.png`) |
| `demo.py` | Two-minute terminal demo: the circuit, one image step by step, live accuracy and cost |
| `features.pt` | MobileNetV2 features of all images, split by orbital photo |
| `runs/`, `shot_runs/` | Per-run results (JSON) and the saved 10-qubit models |
| `results_summary.csv`, `per_class_summary.csv`, `shots_summary.csv` | Summary tables |
 
## Running it
 
```bash
conda create -n quantum python=3.11 -y && conda activate quantum
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
 
python qlayer_hirise.py summarize      # tables from the saved runs
python make_figures.py                 # figures
python demo.py                         # terminal demo
 
# Reproducing from scratch (HiRISE images not included; download from the link above)
python qlayer_hirise.py extract --images <map-proj-v3 folder> --labels <labels-map-proj-v3.txt> --group-by photo
python qlayer_hirise.py sweep --qubits 6 8 10 --seeds 0 1 2 --init small
python qlayer_hirise.py sweep --qubits 6 8 10 --seeds 0 1 2 --init small --no-entangle
python qlayer_hirise.py probe
python qlayer_hirise.py shots --qubits 10 --no-entangle --seeds 0 1 2
```
 
Run `python qlayer_hirise.py -h` for all options.