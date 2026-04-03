from load import load_data, get_target
from scale import scaler
import os
import pandas as pd

pipeline = [
    scaler
]

if __name__ == "__main__":
    print(os.getcwd())

    spectra_df, metadata_df = load_data()
    target_column = get_target()

    y = metadata_df[target_column]

    X = spectra_df

    for step in pipeline:
        X = step(X)
    
    X.to_csv("data/processed/X.csv", index=False)
    y.to_csv("data/processed/y.csv", index=False)

    