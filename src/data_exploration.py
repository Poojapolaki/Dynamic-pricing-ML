import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Excel dataset
df = pd.read_excel('../data/Data Set.xlsx')

# Overview
print(df.info())
print(df.describe())
print(df.head())

# Check missing values
print(df.isnull().sum())

# Visualize Requested Amount distribution
plt.figure(figsize=(10,5))
sns.histplot(df['Requested_Amount'], bins=50, kde=True)
plt.title("Requested Amount Distribution")
plt.show()


