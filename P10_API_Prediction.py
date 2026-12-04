from flask import Flask
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

app = Flask(	name	)
X, y = load_iris(return_X_y=True)
m = DecisionTreeClassifier().fit(X, y)

print("Prediction:", m.predict([[5.1, 3.5, 1.4, 0.2]]))
