import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# Load segmented dataset
df = pd.read_excel('../data/Data_Set_segmented.xlsx')

# Prepare time series (sum of Requested_Amount per day)
df['application_creation_date'] = pd.to_datetime(df['application_creation_date'])
df_ts = df.groupby('application_creation_date')['Requested_Amount'].sum().reset_index()
df_ts.rename(columns={'application_creation_date':'ds', 'Requested_Amount':'y'}, inplace=True)

# Prophet model
model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
model.fit(df_ts)

# Forecast next 30 days
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

# Plot forecast
model.plot(forecast)
plt.title("Forecasted Requested Amount")
plt.show()

# Save forecast
forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_excel('../data/Forecasted_Demand.xlsx', index=False)
print("Forecast saved!")
