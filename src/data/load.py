import pandas as pd
import yaml
import numpy as np

config_path = "configs/data.yaml"

config = None
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads the dataset from the specified path in the config file, and returns two DataFrames: one for the spectra and one for the metadata. The function reads all files specified in the config file and concatenates them into single DataFrames.
    """
    path = config["paths"]["raw_path"]
    files = config["paths"]["files"]

    if len(files) == 0:
        raise ValueError("No files specified in the config file.")

    print(f"Loading data from {len(files)} files...")
    print(f"Reading file: {files[0]}")
    obj = pd.read_pickle(path + files[0])

    spectra = obj["spectra"]
    metadata_df = obj["metadata"]

    spectra_df = pd.DataFrame(spectra)

    for file in files[1:]:
        print(f"Reading file: {file}")
        obj = pd.read_pickle(path + file)
        spectra = obj["spectra"]
        metadata = obj["metadata"]

        spectra_df = pd.concat([spectra_df, pd.DataFrame(spectra)], ignore_index=True)
        metadata_df = pd.concat([metadata_df, pd.DataFrame(metadata)], ignore_index=True)

    return spectra_df, metadata_df

def load_npy_data() -> tuple[np.ndarray, np.ndarray]:
    path = config["paths"]["processed_path"]
    X = np.load(f"{path}X.npy")
    y = np.load(f"{path}y.npy")
    return X, y

def load_test_data() -> np.ndarray:
    path = config["paths"]["raw_path"]
    X = pd.read_csv(f"{path}X_test.csv").values
    return X

def get_target():
    """
    Returns the target column name from the config file.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config["schema"]["target_column"]
    
if __name__ == "__main__":
    df, metadata = load_data()
    print(df)
    print(metadata)