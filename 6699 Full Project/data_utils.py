import struct
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split


def _load_images(filepath):
    with open(filepath, 'rb') as f:
        _, n, rows, cols = struct.unpack('>4I', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols).astype(np.float32) / 255.0


def _load_labels(filepath):
    with open(filepath, 'rb') as f:
        _, n = struct.unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels.astype(np.int64)


def get_data_loaders(data_dir, val_fraction=0.1, batch_size=512, seed=42):
    """
    Load FashionMNIST from the raw binary files in data_dir.
    Returns: train_loader, val_loader, test_loader, ntk_X
      ntk_X: fixed subset of 100 training points for NTK tracking.
    """
    X_tr = _load_images(f"{data_dir}/train-images-idx3-ubyte")
    y_tr = _load_labels(f"{data_dir}/train-labels-idx1-ubyte")
    X_te = _load_images(f"{data_dir}/t10k-images-idx3-ubyte")
    y_te = _load_labels(f"{data_dir}/t10k-labels-idx1-ubyte")

    # Global normalization using training statistics
    mu, sigma = X_tr.mean(), X_tr.std()
    X_tr = (X_tr - mu) / sigma
    X_te = (X_te - mu) / sigma

    X_tr_t = torch.tensor(X_tr)
    y_tr_t = torch.tensor(y_tr)
    X_te_t = torch.tensor(X_te)
    y_te_t = torch.tensor(y_te)

    full_train = TensorDataset(X_tr_t, y_tr_t)
    n_val = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val
    gen = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_train, [n_train, n_val], generator=gen)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_te_t, y_te_t), batch_size=256, shuffle=False)

    # Fixed NTK evaluation subset: 100 balanced samples (10 per class)
    rng = torch.Generator().manual_seed(seed)
    ntk_idx = torch.randperm(n_train, generator=rng)[:100]
    ntk_X = X_tr_t[ntk_idx]

    return train_loader, val_loader, test_loader, ntk_X
