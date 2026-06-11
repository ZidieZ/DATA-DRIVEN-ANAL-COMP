"""
Generate all paper figures from saved .npz results.

Figure layout
─────────────
Fig 1  — Test accuracy vs σ                          (1 panel)
Fig 2  — R_θ and R_W over training epochs            (2 panels)
Fig 3  — R_NTK over training epochs                  (1 panel)
Fig 4  — Phase-diagram: σ vs final regime indicators (2 panels)
Fig 5  — NTK condition number & effective rank at init (2 panels)
Fig 6  — Width sweep: R_θ, R_W, R_NTK vs width       (3 panels)
"""

import os
import glob
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

RESULTS_DIR = "./results"
FIGURES_DIR = "./figures"

# σ values to highlight in dynamics plots
HIGHLIGHT = {
    0.01:  ('#1f4e79', 'σ=0.01'),
    0.10:  ('#2980b9', 'σ=0.10'),
    0.50:  ('#27ae60', 'σ=0.50'),
    1.00:  ('#f39c12', 'σ=1.0 (Xavier)'),
    1.41:  ('#e67e22', 'σ=√2 (He)'),
    2.00:  ('#e74c3c', 'σ=2.0'),
    5.00:  ('#8e44ad', 'σ=5.0'),
    10.00: ('#2c3e50', 'σ=10.0'),
}


# ── Helpers ─────────────────────────────────────────────────────────────────

def _savefig(fig, name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    print(f"Saved {path}")


def _load_sigma_results():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "sigma_*.npz")))
    results = []
    for f in files:
        d = np.load(f)
        results.append({k: d[k] for k in d.files})
    return sorted(results, key=lambda x: float(x['sigma']))


def _color_for_sigma(sigma_val):
    for s, (c, lbl) in HIGHLIGHT.items():
        if abs(float(sigma_val) - s) < 1e-2:
            return c, lbl
    return 'gray', f'σ={sigma_val:.2f}'


# ── Figure 1: accuracy vs σ ─────────────────────────────────────────────────

def fig1_accuracy(results):
    sigmas    = [float(r['sigma'])   for r in results]
    test_accs = [float(r['test_acc']) for r in results]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sigmas, test_accs, 'o-', color='steelblue', lw=2, ms=8, zorder=5)

    for sv, label in [(1.0, 'Xavier\n(σ=1)'), (math.sqrt(2), 'He\n(σ=√2)')]:
        idx = min(range(len(sigmas)), key=lambda i: abs(sigmas[i] - sv))
        ax.axvline(sigmas[idx], color='gray', ls='--', alpha=0.6, lw=1)
        ax.annotate(label, (sigmas[idx], test_accs[idx]),
                    xytext=(4, -22), textcoords='offset points', fontsize=8)

    ax.set_xscale('log')
    ax.set_xlabel('Initialization scale σ', fontsize=12)
    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title('Test Accuracy vs. Initialization Scale σ', fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ── Figure 2: R_θ and R_W over training ─────────────────────────────────────

def fig2_dynamics(results):
    select = [0.01, 0.10, 1.00, 1.41, 5.00]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for r in results:
        sv = float(r['sigma'])
        if not any(abs(sv - s) < 0.02 for s in select):
            continue
        color, label = _color_for_sigma(sv)
        epochs = r['epochs']
        axes[0].plot(epochs, r['R_theta'], color=color, label=label, lw=2)
        axes[1].plot(epochs, r['R_W'],     color=color, label=label, lw=2)

    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel(r'$R_\theta(t) = \|\theta_t-\theta_0\|/\|\theta_0\|$')
    axes[0].set_title('Parameter Displacement')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel(r'$R_W(t) = 1 - \overline{\cos(w_j(t), w_j(0))}$')
    axes[1].set_title('First-Layer Direction Change')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Training-Regime Indicators Over Time', fontsize=13, y=1.01)
    plt.tight_layout()
    return fig


# ── Figure 3: R_NTK over training ───────────────────────────────────────────

def fig3_ntk_drift(results):
    select = [0.10, 1.00, 1.41, 5.00]

    fig, ax = plt.subplots(figsize=(7, 4))
    for r in results:
        sv = float(r['sigma'])
        if not any(abs(sv - s) < 0.02 for s in select):
            continue
        if len(r['R_NTK']) == 0:
            continue
        color, label = _color_for_sigma(sv)
        ax.plot(r['ntk_epochs'], r['R_NTK'],
                color=color, label=label, lw=2, marker='o', ms=6)

    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$R_\Theta(t) = \|K_t - K_0\|_F / \|K_0\|_F$')
    ax.set_title('NTK Drift During Training')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ── Figure 4: phase diagram ──────────────────────────────────────────────────

def fig4_phase(results):
    sigmas       = [float(r['sigma'])       for r in results]
    R_theta_fin  = [float(r['R_theta'][-1]) for r in results]
    R_W_fin      = [float(r['R_W'][-1])     for r in results]
    test_accs    = [float(r['test_acc'])     for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    ax = axes[0]
    ax.plot(sigmas, R_theta_fin, 'b-o', lw=2, label=r'$R_\theta$ (final)')
    ax.plot(sigmas, R_W_fin,     'r-s', lw=2, label=r'$R_W$ (final)')
    ax.set_xscale('log')
    ax.set_xlabel('σ')
    ax.set_ylabel('Final value')
    ax.set_title('Regime Indicators vs σ')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    sc = ax.scatter(R_W_fin, test_accs,
                    c=np.log10(sigmas), cmap='RdYlGn_r', s=100, zorder=5)
    plt.colorbar(sc, ax=ax, label='log₁₀(σ)')
    for i, s in enumerate(sigmas):
        ax.annotate(f'{s:.1f}', (R_W_fin[i], test_accs[i]),
                    xytext=(4, 3), textcoords='offset points', fontsize=7)
    ax.set_xlabel(r'$R_W$ (feature-learning indicator)')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Accuracy vs Feature-Learning Extent')
    ax.grid(True, alpha=0.3)

    plt.suptitle('Lazy vs Feature-Learning Phase Diagram', fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


# ── Figure 5: static NTK diagnostics ────────────────────────────────────────

def fig5_ntk_static():
    path = os.path.join(RESULTS_DIR, "ntk_static.npz")
    if not os.path.exists(path):
        print("ntk_static.npz not found — skipping Fig 5.")
        return None

    d = np.load(path)
    sigmas = d['sigmas']

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.errorbar(sigmas, d['eff_rank_mean'], yerr=d['eff_rank_std'],
                fmt='ko-', lw=2, capsize=4)
    ax.set_xscale('log')
    ax.set_xlabel('σ')
    ax.set_ylabel('Effective Rank')
    ax.set_title('NTK Effective Rank at Initialization')
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.errorbar(sigmas, d['cond_mean'], yerr=d['cond_std'],
                fmt='ko-', lw=2, capsize=4)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('σ')
    ax.set_ylabel('Condition Number κ(K₀)')
    ax.set_title('NTK Condition Number at Initialization')
    ax.grid(True, alpha=0.3)

    plt.suptitle('Static NTK Properties at Initialization', fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


# ── Figure 6: width sweep ────────────────────────────────────────────────────

def fig6_width_sweep():
    path = os.path.join(RESULTS_DIR, "width_sweep.npz")
    if not os.path.exists(path):
        print("width_sweep.npz not found — skipping Fig 6.")
        return None

    d       = np.load(path)
    widths  = np.array(d['widths'])
    sigmas  = np.array(d['sigmas'])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics = [
        ('R_theta', r'$R_\theta$'),
        ('R_W',     r'$R_W$'),
        ('R_NTK',   r'$R_\Theta$'),
    ]

    for ax, (key, ylabel) in zip(axes, metrics):
        for sv, color, ls, lbl in [
            (1.0, 'green', '-',  'σ=1.0 (Xavier)'),
            (5.0, 'red',   '--', 'σ=5.0 (large)'),
        ]:
            mask = np.abs(sigmas - sv) < 0.01
            ax.plot(widths[mask], d[key][mask],
                    color=color, ls=ls, marker='o', lw=2, label=lbl)
        ax.set_xlabel('Hidden Width m')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} vs Width')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Lazy vs Feature-Learning Regime as Width Increases', fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    results = _load_sigma_results()
    if not results:
        print("No sigma sweep results found in ./results/.  Run run_sigma_sweep.py first.")
        return

    _savefig(fig1_accuracy(results),   "fig1_accuracy_vs_sigma.pdf")
    _savefig(fig2_dynamics(results),   "fig2_training_dynamics.pdf")
    _savefig(fig3_ntk_drift(results),  "fig3_ntk_drift.pdf")
    _savefig(fig4_phase(results),      "fig4_phase_diagram.pdf")

    f5 = fig5_ntk_static()
    if f5 is not None:
        _savefig(f5, "fig5_ntk_static.pdf")

    f6 = fig6_width_sweep()
    if f6 is not None:
        _savefig(f6, "fig6_width_sweep.pdf")

    plt.show()


if __name__ == "__main__":
    main()
