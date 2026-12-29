"""Loading, cleaning, splitting, imputation and scaling."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split   # splitting only

SEED = 42
COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
           "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "diabetes.csv"

def load_pima(path):
    """Read the CSV, whether or not its first line is a header."""
    first_cell = path.read_text().split("\n")[0].split(",")[0].strip().strip('"')
    has_header = not first_cell.replace(".", "").isdigit()
    frame = pd.read_csv(path, header=0 if has_header else None)
    assert frame.shape[1] == 9, "Expected 8 features + 1 target"
    frame.columns = COLUMNS
    return frame

FEATURES = COLUMNS[:-1]
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def mark_missing(frame):
    """Replace impossible zeros with NaN."""
    out = frame.copy()
    out[ZERO_IS_MISSING] = out[ZERO_IS_MISSING].replace(0, np.nan)
    return out

def stratified_split(frame, seed):
    """60/20/20 stratified split."""
    X, y = frame[FEATURES].to_numpy(float), frame["Outcome"].to_numpy(int)
    idx = np.arange(len(y))
    train_idx, rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    val_idx, test_idx = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    return [(X[i], y[i], i) for i in (train_idx, val_idx, test_idx)]

class Preprocessor:
    """Median imputation, optional outlier clipping, optional standardization. NumPy only."""
    def __init__(self, scale=True, clip=False):
        self.scale, self.clip = scale, clip

    def fit(self, X):
        self.median = np.nanmedian(X, axis=0)
        filled = np.where(np.isnan(X), self.median, X)
        q1, q3 = np.percentile(filled, [25, 75], axis=0)
        self.low, self.high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        if self.clip:
            filled = np.clip(filled, self.low, self.high)
        self.mean, self.std = filled.mean(axis=0), filled.std(axis=0)
        self.std[self.std == 0] = 1.0                  # avoid division by zero
        return self

    def transform(self, X):
        out = np.where(np.isnan(X), self.median, X)
        if self.clip:
            out = np.clip(out, self.low, self.high)
        if self.scale:
            out = (out - self.mean) / self.std
        return out

def load_splits(seed=SEED):
    """Return raw and preprocessed train/validation/test data (statistics from train only)."""
    parts = stratified_split(mark_missing(load_pima(DATA_PATH)), seed)
    pp = Preprocessor().fit(parts[0][0])
    data = {}
    for name, (X, y, _) in zip(["train", "val", "test"], parts):
        data[f"X_{name}_raw"], data[f"X_{name}"], data[f"y_{name}"] = X, pp.transform(X), y
    return data
