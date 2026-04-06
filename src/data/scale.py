import numpy as np
import pandas as pd

def max_abs_normalize(X):
    """
    Normalizes the input array X by dividing each row by its maximum absolute value. This scales the data to be in the range [-1, 1].
    """
    max_abs_values = np.max(np.abs(X), axis=1, keepdims=True)
    return X / max_abs_values



def resample_spectrum(X):
    # parámetros globales
    L_train = 480
    L_test = 3776

    lambda_min = 4503
    lambda_max = 7374

    lambda_train = np.linspace(lambda_min, lambda_max, L_train)
    lambda_test = np.linspace(lambda_min, lambda_max, L_test)

    X_ = X.values if isinstance(X, pd.DataFrame) else X

    return np.array([np.interp(lambda_test, lambda_train, x) for x in X_])

SCALE_FUNCS = {
    "max_abs_normalize": max_abs_normalize,
    "resample_spectrum": resample_spectrum,
}