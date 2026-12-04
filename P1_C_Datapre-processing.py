import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, Binarizer

# Load dataset
df = pd.read_csv(r"C:\Users\Darshana\Downloads\titanic.csv")
# Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
# Select features
data = df[['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'Survived']].copy()
# Label Encoding 
le = LabelEncoder()
data['Sex'] = le.fit_transform(data['Sex']) 
data['Embarked'] = le.fit_transform(data['Embarked'])
# Feature Scaling
scaler = StandardScaler()
data[['Age', 'Fare']] = scaler.fit_transform(data[['Age', 'Fare']])
# Binarization
binarizer = Binarizer(threshold=df['Fare'].median()) 
data['Fare_Binary'] = binarizer.fit_transform(df[['Fare']])
# Display result
print("Preprocessed Dataset:\n", data.head()) 
print("\nDataset Shape:", data.shape) 
print("\nData Preprocessing Completed!")
