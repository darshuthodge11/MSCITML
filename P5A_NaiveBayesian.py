import pandas as pd
from sklearn.preprocessing
import OrdinalEncoder, LabelEncoder from sklearn.naive_bayes
import CategoricalNB
df = pd.read_csv(r"C:
\Users\Administrator\Downloads\ML_Practicals\naive_bayes_weather.csv")
X = OrdinalEncoder().fit_transform(df.drop('Play', axis=1)) y = LabelEncoder().fit_transform(df['Play'])
model = CategoricalNB() model.fit(X, y)
sample = pd.DataFrame([['Sunny', 'Cool', 'High', 'Strong']], columns=['Outlook', 'Temperature', 'Humidity', 'Wind'])

sample = OrdinalEncoder().fit(df.drop('Play', axis=1)).transform(sample)
print("Predicted Class:", LabelEncoder().fit(df['Play']).inverse_transform(model.predict(sample))[0])
