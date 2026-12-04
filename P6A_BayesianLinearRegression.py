import os os.chdir(r"C:\Users\Administrator\Downloads\ML_Practicals")
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model
import BayesianRidge
df = pd.read_csv("linear_regression.csv")
X, y = df[["Study_Hours"]], df["Exam_Score"]

m = BayesianRidge().fit(X, y)
print("Prediction:", m.predict([[5]])[0])
print("Posterior Std:", m.predict([[5]], return_std=True)[1][0])

plt.scatter(X, y)
plt.plot(X, m.predict(X), color="red") plt.show()
