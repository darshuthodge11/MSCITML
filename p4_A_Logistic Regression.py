import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection
import train_test_split from sklearn.linear_model
import LogisticRegression
from sklearn.metrics
import accuracy_score, precision_score, recall_score, roc_curve
# Load dataset
df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\breast_cancer.csv") # Select features and target
X = df.drop(columns=['diagnosis', 'id', 'Unnamed: 32'], errors='ignore')
y = df['diagnosis'].map({'M': 1, 'B': 0})
# Split data
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42
)
# Train model
model = LogisticRegression(max_iter=5000) model.fit(X_train, y_train)
# Predict
pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall:", recall_score(y_test, pred))

# ROC Curve
prob = model.predict_proba(X_test)[:, 1] fpr, tpr, _ = roc_curve(y_test, prob)

plt.plot(fpr, tpr) plt.plot([0, 1], [0, 1], '--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()
