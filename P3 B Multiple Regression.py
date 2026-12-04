import pandas as pd
from sklearn.linear_model
import LinearRegression
from sklearn.metrics
import r2_score, mean_squared_error

df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\linear_regression.csv")

X = df[['Study_Hours', 'Sleep_Hours', 'Practice_Score', 'Study_Hours_Related']] y = df['Exam_Score']

model = LinearRegression() model.fit(X, y)
pred = model.predict(X)

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("R2 Score:", r2_score(y, pred))
print("MSE:", mean_squared_error(y, pred))
print("Correlation:\n", X.corr())
print("Predictions:", pred[:5])
