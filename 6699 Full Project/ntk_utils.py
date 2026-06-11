"""
Neural Tangent Kernel utilities and training-regime metrics.

Three key metrics track whether a network is in the lazy (NTK) regime
or the feature-learning (mean-field) regime:

  R_theta(t) = ||θ_t - θ_0|| / ||θ_0||          — parameter displacement
  R_W(t)     = 1 - mean_j cos(w_j(t), w_j(0))   — first-layer direction change
  R_NTK(t)   = ||K_t - K_0||_F / ||K_0||_F       — NTK drift

Lazy regime:  all three → 0 as width m → ∞
Feature learning: all three = O(1) regardless of width
"""

import torch
import numpy as np


# ---------------------------------------------------------------------------
# Empirical NTK
# ---------------------------------------------------------------------------

def compute_ntk(model, X, output_dim=10):
    """
    Compute the empirical NTK matrix K[i,j] = <J(x_i), J(x_j)>_param-space.

    The Jacobian J(x) is the (output_dim × n_params) matrix of partial
    derivatives of the network output w.r.t. all parameters. We flatten it
    so K[i,j] = J_i.flatten() · J_j.flatten() (inner product summed over
    all output components and all parameters).

    Args:
        model: FCN instance (requires_grad parameters)
        X:     [n, d] tensor of inputs
        output_dim: number of output classes

    Returns:
        K: [n, n] float tensor on CPU
    """
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    n = len(X)

    jacobians = []
    for i in range(n):
        x_in = X[i:i + 1]  # [1, d]
        out = model(x_in)   # [1, output_dim]

        grads_k = []
        for k in range(output_dim):
            retain = (k < output_dim - 1)
            g = torch.autograd.grad(
                out[0, k], params,
                retain_graph=retain,
                create_graph=False,
            )
            grads_k.append(torch.cat([gg.flatten() for gg in g]))

        J = torch.stack(grads_k).reshape(-1).detach()  # [output_dim * n_params]
        jacobians.append(J)

    J_all = torch.stack(jacobians)        # [n, output_dim * n_params]
    K = (J_all @ J_all.T).cpu()           # [n, n]
    return K


# ---------------------------------------------------------------------------
# Regime metrics
# ---------------------------------------------------------------------------

def ntk_relative_drift(K_t, K_0):
    """||K_t - K_0||_F / ||K_0||_F"""
    return ((K_t - K_0).norm('fro') / K_0.norm('fro')).item()


def param_relative_displacement(params_t, params_0):
    """||θ_t - θ_0||_2 / ||θ_0||_2"""
    return ((params_t - params_0).norm() / params_0.norm()).item()


def weight_direction_change(W_t, W_0):
    """
    1 - mean cosine similarity between corresponding rows of W_t and W_0.
    Rows are the outgoing weight vectors of the first layer; their direction
    encodes which features each neuron detects.  A large value means neurons
    have rotated — feature learning.  A small value means lazy training.
    """
    eps = 1e-8
    W_t_n = W_t / (W_t.norm(dim=1, keepdim=True) + eps)
    W_0_n = W_0 / (W_0.norm(dim=1, keepdim=True) + eps)
    cos_sim = (W_t_n * W_0_n).sum(dim=1)   # [n_neurons]
    return (1.0 - cos_sim.mean()).item()


# ---------------------------------------------------------------------------
# NTK spectrum diagnostics
# ---------------------------------------------------------------------------

def ntk_effective_rank(K):
    """
    Effective rank = exp(entropy of normalised eigenvalue distribution).
    A high effective rank means the NTK spreads signal across many directions
    (good conditioning); a low value means it is concentrated on few modes.
    """
    eigvals = torch.linalg.eigvalsh(K).clamp(min=0.0)
    total = eigvals.sum()
    if total < 1e-12:
        return 1.0
    p = eigvals / total
    p = p[p > 1e-10]
    entropy = -(p * p.log()).sum()
    return entropy.exp().item()


def ntk_condition_number(K):
    """κ(K) = λ_max / λ_min (ignoring near-zero eigenvalues)."""
    eigvals = torch.linalg.eigvalsh(K).clamp(min=0.0)
    lmax = eigvals.max().item()
    pos = eigvals[eigvals > 1e-8]
    if len(pos) == 0:
        return float('inf')
    lmin = pos.min().item()
    return lmax / lmin
