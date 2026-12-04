import os
os.chdir(r"C:\Users\Administrator\Downloads\ML_Practicals")

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

X = pd.read_csv("linear_regression.csv")[["Study_Hours", "Exam_Score"]]
m = GaussianMixture(n_components=2, random_state=42).fit(X)
y = m.predict(X)
print("Clusters:", y)
print("Density:", m.score_samples(X))
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=y)
plt.show()

