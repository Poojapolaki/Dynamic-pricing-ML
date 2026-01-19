import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load segmented dataset
df = pd.read_excel('../data/Data_Set_segmented.xlsx')

# Features and target
X = df[['Segment', 'Cost_Of_Vehicle', 'cluster', 'Ex_Showroom_Price']]
y = df['Requested_Amount']  # Keep in real units

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")
print(f"R2 Score: {r2:.2f}")

# Save predicted prices
df_test = X_test.copy()
df_test['Predicted_Price'] = y_pred
df_test.to_excel('../data/Predicted_Prices.xlsx', index=False)
print("Predicted prices saved!")
