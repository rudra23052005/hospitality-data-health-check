from pathlib import Path
import numpy as np
import pandas as pd


rand = np.random.default_rng(42)

total_records = 12000


base_start = np.datetime64("2024-01-01")
day_span = 731
day_shifts = rand.integers(0, day_span, size=total_records)
checkin_dates = pd.to_datetime(base_start) + pd.to_timedelta(day_shifts, unit="D")


advance_days = rand.integers(0, 91, size=total_records)
booked_dates = checkin_dates - pd.to_timedelta(advance_days, unit="D")

hotel_names = [
    "The Oberoi Villas",
    "The Leela Palace",
    "Taj Lake Palace",
    "The Rambagh Palace",
]   
offerings = ["Heritage Suite", "Deluxe Room", "Fine Dining", "Banquet & Events"]
sales_channels = [ "Direct Website", "OTA", "Travel Agent", "Corporate"]
booking_states = [ "Confirmed", "Cancelled", "No-Show"]

hotels = rand.choice(hotel_names, size=total_records, p=[0.30, 0.28, 0.22, 0.20])
services = rand.choice(offerings, size=total_records, p=[0.25, 0.40, 0.20, 0.15])
channels = rand.choice(sales_channels, size=total_records, p=[0.35, 0.35, 0.15, 0.15])
states = rand.choice(booking_states, size=total_records, p=[0.78, 0.16, 0.06])

stay_nights = rand.integers(1, 7, size=total_records)
num_guests = rand.integers(1, 6, size=total_records)


starting_rates = {
    "The Oberoi Villas": 65000,
    "The Leela Palace": 30000,
    "Taj Lake Palace": 80000,
    "The Rambagh Palace": 45000,
}
raw_rates = np.array([starting_rates[hotel] for hotel in hotels], dtype=float)


checkin_months = checkin_dates.month.to_numpy()
season_factor = np.where(
    np.isin(checkin_months, [11, 12, 1, 2]),
    1.25,
    np.where(np.isin(checkin_months, [6, 7, 8]), 0.85, 1.0),
)

daily_jitter = rand.uniform(0.85, 1.15, size=total_records)
final_rate = np.round(raw_rates * season_factor * daily_jitter, 2)


billable_units = np.where(np.isin(services, ["Heritage Suite", "Deluxe Room"]), stay_nights, 1)
total_amount = np.round(final_rate * billable_units, 2)

sales_df = pd.DataFrame({
    "booking_id": [f"BK{100000 + idx}" for idx in range(total_records)],
    "booking_date": booked_dates.strftime("%Y-%m-%d"),
    "checkin_date": checkin_dates.strftime("%Y-%m-%d"),
    "property_name": hotels,
    "service_category": services,
    "booking_channel": channels,
    "booking_states": states,
    "nights_stayed": stay_nights,
    "guests_count": num_guests,
    "unit_price_inr": final_rate,
    "revenue_inr": total_amount,
})


extra_dupes = sales_df.sample(n=150, random_state=42)
sales_df = pd.concat([sales_df, extra_dupes], ignore_index=True)

blank_guests = rand.choice(sales_df.index, size=120, replace=False)
sales_df.loc[blank_guests, "guests_count"] = np.nan

blank_revenue = rand.choice(sales_df.index, size=90, replace=False)
sales_df.loc[blank_revenue, "revenue_inr"] = np.nan

mixed_case = rand.choice(sales_df.index, size=200, replace=False)
sales_df.loc[mixed_case, "booking_states"] = sales_df.loc[mixed_case, "booking_states"].str.lower()

neg_outliers = rand.choice(sales_df.index, size=15, replace=False)
sales_df.loc[neg_outliers, "revenue_inr"] = -5000.0

high_outliers = rand.choice(sales_df.index, size=10, replace=False)
sales_df.loc[high_outliers, "revenue_inr"] = 950000.0

data_folder = Path("data")
data_folder.mkdir(exist_ok=True)
csv_out = data_folder / "raw_hospitality_sales.csv"
sales_df.to_csv(csv_out, index=False)

print(f"Saved {len(sales_df)} rows to {csv_out}")