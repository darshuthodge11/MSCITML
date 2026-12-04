import pandas as pd
from sklearn.linear_model
import LinearRegression
from sklearn.metrics
import r2_score, mean_squared_error
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\linear_regression.csv")

# Select input and output X = df[['Study_Hours']]
y = df['Exam_Score']

# Fit model
model = LinearRegression()
model.fit(X, y)

# Predictions
pred = model.predict(X)

# Coefficients
print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)

# Evaluation
print("R-squared:", r2_score(y, pred))
print("MSE:", mean_squared_error(y, pred))

# Plot plt.scatter(X, y)
plt.plot(X, pred, color='red')
plt.xlabel("Study Hours") plt.ylabel("Exam Score")
plt.title("Simple Linear Regression")
plt.show()
