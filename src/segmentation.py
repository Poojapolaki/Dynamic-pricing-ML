import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# Step 1: Load cleaned data
# ==========================
df = pd.read_excel('../data/Data_Set_clean.xlsx')

# ==========================
# Step 2: Handle extreme outliers
# ==========================
# Cap Requested_Amount and Cost_Of_Vehicle at 99th percentile
cap_requested = df['Requested_Amount'].quantile(0.99)
cap_cost = df['Cost_Of_Vehicle'].quantile(0.99)

df['Requested_Amount_capped'] = df['Requested_Amount'].apply(lambda x: min(x, cap_requested))
df['Cost_Of_Vehicle_capped'] = df['Cost_Of_Vehicle'].apply(lambda x: min(x, cap_cost))

# ==========================
# Step 3: Apply log transformation
# ==========================
df['Requested_Amount_log'] = np.log1p(df['Requested_Amount_capped'])
df['Cost_Of_Vehicle_log'] = np.log1p(df['Cost_Of_Vehicle_capped'])

# ==========================
# Step 4: Select features for clustering
# ==========================
features = ['Requested_Amount_log', 'Cost_Of_Vehicle_log', 'Segment']
X = df[features]

# ==========================
# Step 5: Scale features
# ==========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================
# Step 6: Apply K-Means clustering
# ==========================
k = 3  # You can change to 4-5 clusters if needed
kmeans = KMeans(n_clusters=k, random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)

# Check cluster distribution
print("Cluster counts after log transform and scaling:")
print(df['cluster'].value_counts())

# ==========================
# Step 7: Visualize clusters
# ==========================
plt.figure(figsize=(10,6))
sns.scatterplot(
    x='Requested_Amount_log',
    y='Cost_Of_Vehicle_log',
    hue='cluster',
    data=df,
    palette='Set2',
    alpha=0.7
)
plt.title("Balanced Clusters after Log Transform + Scaling")
plt.xlabel("Log(Requested Amount)")
plt.ylabel("Log(Cost of Vehicle)")
plt.legend(title='Cluster')
plt.show()

# ==========================
# Step 8: Save segmented dataset
# ==========================
df.to_excel('../data/Data_Set_segmented.xlsx', index=False)
print("Segmentation completed and saved as Data_Set_segmented.xlsx")
