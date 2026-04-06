from scale import SCALE_FUNCS
from features import FEATURE_FUNCS
from load import load_data, get_target
import os
import yaml

import numpy as np

config_path = "configs/data.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)
    
pipeline_X = [
    SCALE_FUNCS["resample_spectrum"],
    lambda X: FEATURE_FUNCS[config["continuum_estimation"]["method"]](X, **config["continuum_estimation"]["params"]),
    FEATURE_FUNCS[config["derivative_estimation"]["method"]],
    SCALE_FUNCS[config["scaling"]["method"]],
]

pipeline_y = [
    FEATURE_FUNCS[config["encoding"]["method"]]
]

if __name__ == "__main__":
    print(os.getcwd())

    spectra_df, metadata_df = load_data()
    target_column = get_target()

    y = metadata_df[target_column]

    X = spectra_df

    for step in pipeline_X:
        X = step(X)
    
    for step in pipeline_y:
        y = step(y)

    processed_path = config["paths"]["processed_path"]

    np.save(f"{processed_path}X.npy", X.astype(np.float32))
    np.save(f"{processed_path}y.npy", y.astype(np.float32))

    