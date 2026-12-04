import pandas as pd # Create dataset
data = {
'Sky': ['Sunny', 'Sunny', 'Rainy', 'Sunny'],
'AirTemp': ['Warm', 'Warm', 'Cold', 'Warm'],
'Humidity': ['Normal', 'High', 'High', 'High'],
'Wind': ['Strong', 'Strong', 'Strong', 'Strong'],
'Water': ['Warm', 'Warm', 'Warm', 'Cool'],
'Forecast': ['Same', 'Same', 'Change', 'Change'],
'EnjoySport': ['Yes', 'Yes', 'No', 'Yes']
}
pd.DataFrame(data).to_csv( r"C:\Users\Administrator\Downloads\ML_Practicals\find_s.csv", index=False)
# Read CSV file
df = pd.read_csv(r"C:\Users\Administrator\Downloads\ML_Practicals\find_s.csv")
print("Training Dataset:\n", df)

# FIND-S Algorithm h = None

for row in df[df['EnjoySport'] == 'Yes'].iloc[:, :-1].values: if h is None:
h = list(row) else:
for i in range(len(h)): if h[i] != row[i]:
h[i] = '?'

print("\nFinal Specific Hypothesis:", h)
