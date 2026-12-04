import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree
import DecisionTreeClassifier, plot_tree from sklearn.model_selection
import train_test_split
from sklearn.metrics
import accuracy_score
df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\iris.csv")

X = df.drop('species', axis=1) y = df['species']

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42
)
model = DecisionTreeClassifier(max_depth=3, random_state=42) model.fit(X_train, y_train)
pred = model.predict(X_test) print("Predictions:", pred)
print("Accuracy:", accuracy_score(y_test, pred))

plt.figure(figsize=(12, 6))
plot_tree(model, feature_names=X.columns, class_names=model.classes_, filled=True) plt.show()
