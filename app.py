import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from data import generate_data
from utils import linear_model, sigmoid, decision_boundary
from model import logistic_model, train, predict

from sklearn.linear_model import LogisticRegression

# Title
st.title("📊 Logistic Regression Visualizer")

df = generate_data()
X = df["X"].values
y = df["y"].values

st.write("### Dataset Preview")
st.write(df.head())

st.subheader("Linear Model Limitation")

fig1, ax1 = plt.subplots()
ax1.scatter(X, y)
ax1.plot(X, linear_model(X), color='red')
ax1.set_title("Linear Model Output")
st.pyplot(fig1)

st.subheader("Sigmoid Function")

fig2, ax2 = plt.subplots()
ax2.plot(X, sigmoid(X))
ax2.set_title("Sigmoid Curve")
st.pyplot(fig2)

st.subheader("Logistic Model Training")

w, b = train(X, y)
prob = logistic_model(X, w, b)

fig3, ax3 = plt.subplots()
ax3.scatter(X, y)
ax3.plot(X, prob, color='green')
ax3.set_title("Logistic Curve")
st.pyplot(fig3)

st.subheader("Decision Boundary")

pred = decision_boundary(prob)
st.write(pred)

st.subheader("Predictions")

st.write(predict(X, w, b))

st.subheader("Sklearn Comparison")

model = LogisticRegression()
model.fit(X.reshape(-1, 1), y)

sk_pred = model.predict(X.reshape(-1, 1))
st.write(sk_pred)