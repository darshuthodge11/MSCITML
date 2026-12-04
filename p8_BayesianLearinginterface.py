import pandas as pd
from sklearn.naive_bayes import GaussianNB

df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\iris.csv") X, y = df.iloc[:, :-1], df.iloc[:, -1]
model = GaussianNB().fit(X, y)

print("Predicted Class:", model.predict([[5.1, 3.5, 1.4, 0.2]])[0])
print("Class Probabilities:", model.predict_proba([[5.1, 3.5, 1.4, 0.2]]))
