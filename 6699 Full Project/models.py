import math
import torch
import torch.nn as nn


class FCN(nn.Module):
    """
    Two-hidden-layer FCN with σ-parameterized initialization.
    Weights are drawn as W_ij ~ N(0, σ² / n_in), which unifies:
      σ=1       → Xavier-like (std = 1/sqrt(n_in))
      σ=sqrt(2) → He/Kaiming  (std = sqrt(2)/sqrt(n_in))
      σ>>1      → large-signal / lazy regime
      σ<<1      → vanishing-signal regime
    """

    def __init__(self, input_dim=784, hidden_dims=None, output_dim=10,
                 sigma=1.0, use_bn=False, dropout_p=0.0):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.sigma = sigma

        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            if use_bn:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout_p > 0.0:
                layers.append(nn.Dropout(dropout_p))
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))

        self.net = nn.Sequential(*layers)
        self._init_weights(sigma)

    def _init_weights(self, sigma):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                n_in = m.weight.shape[1]
                std = sigma / math.sqrt(n_in)
                nn.init.normal_(m.weight, mean=0.0, std=std)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))

    def get_flat_params(self):
        """Return a detached copy of all parameters concatenated."""
        return torch.cat([p.detach().flatten() for p in self.parameters()])

    def get_first_layer_weights(self):
        """Return a detached copy of the first linear layer's weight matrix."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                return m.weight.detach().clone()
        return None
