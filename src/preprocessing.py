import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_excel('../data/Data Set.xlsx')

# Drop columns with too many missing values
df.drop(columns=['No_Of_Years_At_Business'], inplace=True)

# Fill missing numeric values
numeric_cols = ['Requested_Amount', 'Cost_Of_Vehicle', 'Ex_Showroom_Price', 'Emi_Amount']
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values
categorical_cols = ['Segment', 'Product_Line', 'Gender_Desc', 'Marital_Status_Desc']
for col in categorical_cols:
    df[col] = df[col].fillna('Unknown')

# Encode categorical columns
le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))

# Save cleaned dataset
df.to_excel('../data/Data_Set_clean.xlsx', index=False)
print("Preprocessing done and saved as Excel!")
