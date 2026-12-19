from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_charts(
        clean_csv="data/cleaned_hospitality_sales.csv",
        out_dir="charts",
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(clean_csv)
    df["booking_date"] = pd.to_datetime(df["booking_date"], errors="coerce")
    df["checkin_date"] = pd.to_datetime(df["checkin_date"], errors="coerce")
    df["month"] = df["checkin_date"].dt.to_period("M").astype(str)
    df["month_num"] = df["checkin_date"].dt.month
    df["weekday"] = df["checkin_date"].dt.day_name()
    df["lead_days"] = (df["checkin_date"] - df["booking_date"]).dt.days

    notes = []

    m_rev = df.groupby("month")["revenue_inr"].sum()
    plt.figure(figsize=(11, 4.5))
    plt.plot(m_rev.index, m_rev.values, marker="o")
    plt.title("Monthly Revenue Trend (2024-2025)")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Revenue (INR)")
    plt.tight_layout()
    plt.savefig(out_path / "01_monthly_revenue_trend.png", dpi=150)
    plt.close()
    notes.append("01_monthly_revenue_trend.png: Tracks revenue over time; peak months align with winter/wedding demand.")


    p_rev = df.groupby("property_name")["revenue_inr"].sum().sort_values(ascending=True)
    plt.figure(figsize=(9, 4.5))
    plt.barh(p_rev.index, p_rev.values)
    plt.title("Total Revenue by Property")
    plt.xlabel("Revenue (INR)")
    plt.tight_layout()
    plt.savefig(out_path / "02_revenue_by_property.png", dpi=150)
    plt.close()
    notes.append("02_revenue_by_property.png: shows which heritage properties carry the biggest share of total sales.")
    
    
    c_rev = df.groupby("service_category")["revenue_inr"].sum().sort_values(ascending=False)
    plt.figure(figsize=(8, 4.5))
    plt.bar(c_rev.index, c_rev.values)
    plt.title("Revenue by Service Category")
    plt.ylabel("Revenue (INR)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path / "03_revenue_by_category.png", dpi=150)
    plt.close()
    notes.append("03_revenue_by_category.png: compare room/suite stays against dining and banquet revenue")


    ch_cnt = df["booking_channel"].value_counts()
    plt.figure(figsize=(8, 4.5))
    plt.bar(ch_cnt.index, ch_cnt.values)
    plt.title("Booking Count by Channel")
    plt.ylabel("Bookings")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path / "04_bookings_by_channel.png", dpi=150)
    plt.close()
    notes.append("04_bookings_by_channel.png: Highlights relianceon direct vs. OTA and corporate channels.")


    ch_rev = df.groupby("booking_channel") ["revenue_inr"].sum().sort_values(ascending=False)
    plt.figure(figsize=(8, 4.5))
    plt.bar(ch_rev.index, ch_rev.values)
    plt.title("Revenue by Booking Channel")
    plt.ylabel("Revenue (INR)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path / "05_revenue_by_channel.png", dpi=150)
    plt.close()
    notes.append("05_revenue_by_channel.png: Contrasts volume vs. ticket size across booking channles")


    st_cnt = df["booking_states"].value_counts()
    plt.figure(figsize=(7, 4.5))
    plt.bar(st_cnt.index, st_cnt.values)
    plt.title("Bookings by States")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path / "06_booking_counts.png", dpi=150)
    plt.close()
    notes.append("06_booking_states_counts.png: Shows confirmed bookings vs. cancellations and no-shows")


    s_avg = df.groupby("month_num")["revenue_inr"].mean()
    plt.figure(figsize=(8.5, 4.5))
    plt.bar(s_avg.index.astype(str), s_avg.values)
    plt.title("Average Revenue per Booking by Month")
    plt.xlabel("Month (1-12)")
    plt.ylabel("Avg Revenue (INR)")
    plt.tight_layout()
    plt.savefig(out_path / "07_seasonality_avg_revenue.png", dpi=150)
    plt.close()
    notes.append("07_seasonality_avg_revenue.png: Confirms seasonal swings across winter peaks and monsoon dips.")


    order_days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    d_cnt = df["weekday"].value_counts().reindex(order_days)
    plt.figure(figsize=(9, 4.5))
    plt.bar(d_cnt.index, d_cnt.values)
    plt.title("Check-Ins by Day of Week")
    plt.ylabel("Bookings")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path / "08_checkins_by_weekday.png", dpi=150)
    plt.close()
    notes.append("08_checkins_by_weekday.png: Shows weekend vs. weekday arrival patterns.")


    plt.figure(figsize=(8.5, 4.5))
    plt.hist(df["revenue_inr"], bins=40)
    plt.title("Revenue Distribution (Post-Cleaning)")
    plt.xlabel("Revenue (INR)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_path / "09_revenue_histogram.png", dpi=150)
    plt.close()
    notes.append("09_revenue_histogram.png: Right-skewed distribution after capping extreme spikes.")


    cats = sorted(df["service_category"].unique())
    box_data = [df.loc[df["service_category"] == c, "revenue_inr"].values for c in cats]
    plt.figure(figsize=(9, 4.8))
    plt.boxplot(box_data, label=cats, showfliers=False)
    plt.title("Revenue Spread by Service Category (No Outliers)")
    plt.ylabel("Revenue (INR)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path / "10_revenue_boxplot_category.png", dpi=150)
    plt.close()
    notes.append("10_revenue_boxplot_category.png: Compares median spend and spread across offerings.")


    lead_days = (df["checkin_date"] - df["booking_date"]).dt.days.dropna()
    plt.figure(figsize=(8.5, 4.5))
    plt.hist(lead_days.clip(lower=0, upper=90), bins=30)
    plt.title("Booking Lead Time Distribution (Days)")
    plt.xlabel("Days Between Booking and Check-In")
    plt.ylabel("Bookings")
    plt.tight_layout()
    plt.savefig(out_path / "11_lead_time_distribution.png", dpi=150)
    plt.close()
    notes.append(f"11_lead_time_distribution.png: Lead times span 0-90 days (mean {lead_days.mean():.1f}d, median {lead_days.median():.1f}d).")



    obs_file = out_path / "eda_observations.txt"
    obs_file.write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(f"Generated {len(notes)} charts in '{out_dir}/' and notes in '{obs_file}'.")


if __name__ == "__main__":
    make_charts()



                                        
