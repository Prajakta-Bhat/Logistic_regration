import numpy as np
import pandas as pd

def generate_data():
    np.random.seed(0)
    X = np.linspace(0, 10, 50)
    y = (X > 5).astype(int)
    return pd.DataFrame({"X": X, "y": y})