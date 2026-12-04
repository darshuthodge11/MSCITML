import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\iris.csv") X, y = df.drop("species", axis=1), df["species"]

params = {"max_depth": [2, 3, 4, 5], "criterion": ["gini", "entropy"]}

grid = GridSearchCV(DecisionTreeClassifier(), params, cv=5).fit(X, y) print("Grid Best:", grid.best_params_, grid.best_score_)

random = RandomizedSearchCV(DecisionTreeClassifier(), params, cv=5, n_iter=4, random_state=42).fit(X, y)
print("Random Best:", random.best_params_, random.best_score_)
