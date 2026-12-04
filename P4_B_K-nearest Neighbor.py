import pandas as pd
from sklearn.model_selection
import train_test_split from sklearn.neighbors
import KNeighborsClassifier from sklearn.metrics import accuracy_score
df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\iris.csv") X = df.drop('species', axis=1)
y = df['species']

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42
)

model = KNeighborsClassifier(n_neighbors=3) model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Predictions:", pred)
print("Actual:", y_test.values)
print("Accuracy:", accuracy_score(y_test, pred))
print("Correct Predictions:", sum(pred == y_test.values))
print("Wrong Predictions:", sum(pred != y_test.values))

# Classify one test sample
print("Test Sample Prediction:", model.predict([X_test.iloc[[0]].values[0]]))
