from scipy.ndimage import percentile_filter
import numpy as np
import pandas as pd

def estimate_continuum(X, q=90, size=51):
    return np.apply_along_axis(
        lambda row: percentile_filter(row, percentile=q, size=size),
        axis=1,
        arr=X
    )

def scaler(df):
    """
    Scales the dataframe using normalization (x - mean) / std for each ROW.
    """
    continuum = estimate_continuum(df.values)
    x_norm = df.values / continuum
    mean = np.mean(x_norm, axis=1, keepdims=True)
    std = np.std(x_norm, axis=1, keepdims=True)
    scaled = (x_norm - mean) / std
    return pd.DataFrame(scaled, columns=df.columns)
