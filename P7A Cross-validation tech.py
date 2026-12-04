import pandas as pd
from sklearn.model_selection import cross_val_score, KFold from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\iris.csv")
X, y = df.drop("species", axis=1), df["species"]

cv = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(DecisionTreeClassifier(), X, y, cv=cv)

print("Fold Scores:", scores)
print("Average Accuracy:", scores.mean())
