import numpy as np
from utils import sigmoid

def logistic_model(x, w=1, b=0):
    return sigmoid(w * x + b)

def train(x, y, lr=0.1, epochs=100):
    w, b = 0, 0
    for _ in range(epochs):
        pred = sigmoid(w * x + b)
        dw = (pred - y).mean()
        w -= lr * dw
    return w, b

def predict(x, w, b):
    prob = sigmoid(w * x + b)
    return (prob >= 0.5).astype(int)