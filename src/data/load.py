import pandas as pd
import yaml

config_path = "configs/data.yaml"

def load_data():
    """
    Loads the dataset from the specified path in the config file, and returns it as a pandas DataFrame.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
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