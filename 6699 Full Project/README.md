# AMATH 482/582 Final Project — Initialization Scale and Training Regime

**Title:** Lazy Training vs. Feature Learning: How Initialization Scale Controls the Training Regime in Neural Networks

**Central question:** How does initialization scale σ (where W_ij ~ N(0, σ²/n_in)) determine whether a network enters the lazy/NTK regime or the feature-learning regime, and what are the consequences for performance and generalization?

---

## Theoretical Setup

All initialization methods unify under a single parameter σ:

| Method       | σ value        | std of W_ij         |
|--------------|----------------|---------------------|
| Xavier/Glorot | ≈ 1.0         | 1/√n_in             |
| He/Kaiming   | √2 ≈ 1.41      | √2/√n_in            |
| Random Normal (large) | 5–10  | 5/√n_in to 10/√n_in |

Three metrics track which regime the network is in:

| Metric | Formula | Lazy regime | Feature-learning |
|--------|---------|-------------|------------------|
| R_θ(t) | ‖θ_t − θ_0‖/‖θ_0‖ | → 0 as width ↑ | O(1) |
| R_W(t) | 1 − mean cos(w_j(t), w_j(0)) | → 0 as width ↑ | O(1) |
| R_Θ(t) | ‖K_t − K_0‖_F/‖K_0‖_F | → 0 as width ↑ | O(1) |

---

## Files

| File | Purpose |
|------|---------|
| `models.py` | FCN with σ-parameterized initialization |
| `data_utils.py` | Load FashionMNIST from raw binary files |
| `ntk_utils.py` | NTK computation, R_θ, R_W, R_Θ metrics |
| `run_sigma_sweep.py` | **Main experiment**: sweep σ, train, record all metrics |
| `run_width_sweep.py` | **Width experiment**: fix σ, vary width to check lazy regime |
| `run_ntk_static.py` | NTK condition number & effective rank at initialization |
| `plot_figures.py` | Generate all paper figures from saved results |
| `run_all.py` | Run everything in sequence |

---

## How to Run

```bash
cd /Users/zzd/AMATH482/project

# Run all experiments + figures (~25-40 min on CPU)
python run_all.py

# Or run individually:
python run_ntk_static.py    # ~3-5 min
python run_sigma_sweep.py   # ~15-25 min  (main experiment)
python run_width_sweep.py   # ~8-12 min
python plot_figures.py      # < 1 min
```

Results are saved to `./results/*.npz` and figures to `./figures/*.pdf`.
Each script skips gracefully if results already exist.

---

## Expected Results

**σ sweep (Experiment 1):**
- Test accuracy peaks near σ ∈ [1.0, √2] — the Xavier/He sweet spot
- R_W (feature direction change) is large for σ ∈ [0.5, 2.0] — genuine feature learning
- For σ >> 1: R_NTK stays small (lazy-like behavior, large-scale initialization)
- For σ << 0.1: training is slow (vanishing gradient)

**Width sweep (Experiment 2):**
- σ=5.0: R_theta, R_W, R_NTK should decrease as width m increases → confirms lazy regime
- σ=1.0: R_theta, R_W, R_NTK should stay ~ constant → confirms feature learning regime

**Static NTK (Experiment 3):**
- Effective rank peaks near σ ≈ √2 (He init) — best-conditioned NTK at init
- Condition number is minimized near this sweet spot

---

## Connection to Course Themes

- **Theme 2 (Optimization):** The σ-dependent NTK condition number explains why He/Xavier converge faster — they give the best-conditioned gradient descent kernel at initialization.
- **Theme 3 (Generalization):** Feature-learning networks (intermediate σ) achieve better generalization than lazy networks (large σ), which are essentially kernel machines with a fixed NTK.
- **NTK / mean-field scaling:** The width sweep tests the theoretical prediction that lazy training emerges at large width for large σ.

---

## Dependencies

```
torch >= 1.12
torchvision (optional, not required)
numpy
matplotlib
```
