"""
model/input_fn.py
Build PyTorch Tensors and DataLoaders from numpy arrays / pandas DataFrames.

Two public API surfaces:
  - MLP path:  make_tensor, make_mlp_loader
  - TabTransformer path:  make_tab_loader
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def make_tensor(data, dtype=torch.float32):
    """Convert a DataFrame or ndarray to a PyTorch tensor."""
    arr = data.values if hasattr(data, "values") else np.asarray(data)
    return torch.tensor(arr, dtype=dtype)


# ---------------------------------------------------------------------------
# MLP DataLoader
# ---------------------------------------------------------------------------

def make_mlp_loader(X, y, batch_size: int = 512, shuffle: bool = False) -> DataLoader:
    """
    Build a DataLoader for the flat-feature MLP.

    Parameters
    ----------
    X : DataFrame or ndarray, shape (N, d)
        Feature matrix (float32, NaN-free).
    y : Series or ndarray, shape (N,)
        Integer grade labels  (0=A … 4=F).
    batch_size : int
    shuffle : bool

    Returns
    -------
    DataLoader yielding (x_batch, y_batch) tensors.
    """
    x_t = make_tensor(X, dtype=torch.float32)
    y_arr = y.values if hasattr(y, "values") else np.asarray(y)
    y_t = torch.tensor(y_arr, dtype=torch.long)
    ds = TensorDataset(x_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ---------------------------------------------------------------------------
# TabTransformer DataLoader
# ---------------------------------------------------------------------------

def make_tab_loader(
    cat: np.ndarray,
    num: np.ndarray,
    y,
    batch_size: int = 512,
    shuffle: bool = False,
) -> DataLoader:
    """
    Build a DataLoader for the TabTransformer.

    Parameters
    ----------
    cat : int64 ndarray, shape (N, n_cat)
        Integer-encoded categorical features.
    num : float32 ndarray, shape (N, n_num)
        Numeric sparse features.
    y   : Series or ndarray, shape (N,)
        Integer grade labels.
    batch_size : int
    shuffle : bool

    Returns
    -------
    DataLoader yielding (cat_batch, num_batch, y_batch) tensors.
    """
    cat_t = torch.from_numpy(np.asarray(cat, dtype=np.int64)).long()
    num_t = torch.from_numpy(np.asarray(num, dtype=np.float32)).float()
    y_arr = y.values if hasattr(y, "values") else np.asarray(y)
    y_t = torch.tensor(np.asarray(y_arr, dtype=np.int64)).long()
    ds = TensorDataset(cat_t, num_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)
