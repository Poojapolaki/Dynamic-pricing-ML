import pandas as pd

# Load predicted prices and forecasted demand
df_prices = pd.read_excel('../data/Predicted_Prices.xlsx')
df_forecast = pd.read_excel('../data/Forecasted_Demand.xlsx')

# Use forecast factor = 1 (no scaling issues) or normalized trend
forecast_factor = 1  # you can customize based on business logic

# Dynamic pricing function
def dynamic_price(pred_price, cluster_factor, forecast_factor=1):
    if forecast_factor <= 0:
        forecast_factor = 1
    return pred_price * (1 + 0.05 * cluster_factor) * forecast_factor

# Apply dynamic pricing
df_prices['Dynamic_Price'] = df_prices.apply(
    lambda row: dynamic_price(row['Predicted_Price'], row['cluster'], forecast_factor),
    axis=1
)

# Round prices
df_prices['Dynamic_Price'] = df_prices['Dynamic_Price'].round(2)

# Save final dynamic pricing
df_prices.to_excel('../data/Final_Dynamic_Pricing.xlsx', index=False)
print("Dynamic pricing completed and saved!")

# Quick demo
print(df_prices[['Predicted_Price', 'cluster', 'Dynamic_Price']].head(10))
