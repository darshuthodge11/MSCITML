import pandas as pd
from sklearn.linear_model
import Ridge, Lasso, ElasticNet from sklearn.metrics
import mean_squared_error, r2_score

df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\linear_regression.csv")

X = df[['Study_Hours', 'Sleep_Hours', 'Practice_Score', 'Study_Hours_Related']] y = df['Exam_Score']

for model in [Ridge(), Lasso(), ElasticNet()]: model.fit(X, y)
pred = model.predict(X)
print("\n", model)
print("R2 Score:", r2_score(y, pred))
print("MSE:", mean_squared_error(y, pred))
print("Coefficients:", model.coef_)
