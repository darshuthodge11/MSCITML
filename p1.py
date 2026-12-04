import pandas as pd
# Load dataset
df = pd.read_csv(r"C:\Users\Darshana\Downloads\titanic.csv")
print("Original Dataset:\n",
df.head())
print("\nMissing Values:\n", 
df.isnull().sum())
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0]) 
df.drop(columns=['Cabin'], inplace=True)
# Handle inconsistent data
df['Sex'] = df['Sex'].str.strip().str.lower()
df['Embarked'] = df['Embarked'].str.strip().str.upper()
# Remove duplicates df.drop_duplicates(inplace=True)
# Detect and handle outliers using IQR for col in ['Age', 'Fare']:
Q1 = df[col].quantile(0.25) 
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1
df[col] = df[col].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

# Display cleaned dataset print("\nCleaned Dataset:\n", df.head())
print("\nRemaining Missing Values:\n", df.isnull().sum()) 
print("\nFinal Shape:", df.shape)

print("\nData Cleaning Completed Successfully!")
