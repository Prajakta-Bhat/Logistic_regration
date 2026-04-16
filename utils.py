import numpy as np

def linear_model(x):
    return 0.5 * x + 1

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def decision_boundary(prob):
    return (prob >= 0.5).astype(int)