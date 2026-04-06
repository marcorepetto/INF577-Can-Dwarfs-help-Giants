import numpy as np
import pandas as pd

from scipy.ndimage import percentile_filter

def percentile(X, q=90, size=51):
    return np.apply_along_axis(
        lambda row: percentile_filter(row, percentile=q, size=size),
        axis=1,
        arr=X
    )

from scipy.signal import savgol_filter
def savgol(X, window_length=111, polyorder=3):
    X_filtered = savgol_filter(X, window_length=window_length, polyorder=polyorder, axis=1)
    return X - X_filtered

def gradient(X: np.ndarray) -> np.ndarray:
    d1 = np.gradient(X, axis=1)
    d2 = np.gradient(d1, axis=1)
    X = np.stack([X, d1, d2], axis=-1)
    return X

def spectral_derivative(df: pd.DataFrame, order=[0,1,2]) -> pd.DataFrame:
    """
    Input:
        X: 2D array of shape (n_samples, n_features)
        order: list of integers specifying the derivative orders to compute (0 for original, 1 for first derivative, 2 for second derivative)
    Output:
        A 2D array of shape (n_samples, n_features * len(order)) containing the original spectra and its derivatives.

    Calculates the spectral derivatives of the input spectra X up to the specified order using Fourier Transform. The original spectra (order 0) is included in the output if specified.
    """
    pass
    
def y_to_categorical(y: pd.DataFrame) -> np.ndarray:
    new_y = np.zeros(len(y))
    new_y[y.values == "B"] = 1
    return new_y

FEATURE_FUNCS = {
    "percentile_filter": percentile,
    "savgol_filter": savgol,
    "gradient": gradient,
    "spectral_derivative": spectral_derivative,
    "y_to_categorical": y_to_categorical
}