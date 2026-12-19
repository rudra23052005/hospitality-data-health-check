from datetime import datetime
from pathlib import Path 
import numpy as np
import pandas as pd


def run_cleaner(
        src_path="data/raw_hospitality_sales.csv",
        out_path="data/cleaned_hospitality_sales.csv",
        log_path="logs/cleaning_log.txt",
):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    notes = []

    def add_note(text):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{now}] {text}"
        print(entry)
        notes.append(entry)

    add_note(f"Reading raw file: {src_path}")
    data = pd.read_csv(src_path)
    start_rows = len(data)
    add_note(f"started with {start_rows} rows and {len(data.columns)} columns.")


    dupes = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)
    add_note(f"Removed {dupes} duplicate rows; {len(data)} rows left.")


    for c in ["property_name", "service_category", "booking_channel", "booking_states"]:
        if c in data.columns:
            data[c] = data[c].astype(str).str.strip()

    if "booking_states" in data.columns:
        old_vals = data["booking_states"].copy()
        clean_labels = {
            "confirmed": "Confirmed",
            "cancelled": "Cancelled",
            "no-show": "No-Show",
            "noshow": "No-Show",
        }
        data["booking_states"] = data["booking_states"].map(
            lambda x: clean_labels.get(x.lower(), x)
        )
        fixed_labels = int((old_vals != data["booking_states"]).sum())
        add_note(f"Normalized {fixed_labels} booking_states values.")


    for d_col in ["booking_date", "check_in_date"]:
        if d_col in data.columns:
            data[d_col] = pd.to_datetime(data[d_col], errors="coerce")
            broken_dates = int(data[d_col].isna().sum())
            if broken_dates > 0:
                data = data.dropna(subset=[d_col]).reset_index(drop=True)
            add_note(f"checked {d_col} ({broken_dates} invalid dates dropped).")


        if "guests_count" in data.columns:
            blank_g = int(data["guests_count"].isna().sum())
            med_guests = float(data["guests_count"].median())
            data["guests_count"] = data["guests_count"].fillna(med_guests).round().astype(int)
            add_note(f"Filled {blank_g} missing guests_count entries with median {med_guests}.")


        if "revenue_inr" in data.columns:
            blank_r = int(data["revenue_inr"].isna().sum())
            if {"unit_price_inr", "nights_stayed", "service_category"}.issubset(data.columns):
                room_mask = data["service_category"].str.lower().str.contains("room|suite", na=False)
                estimated = np.where(
                    room_mask,
                    data["unit_price_inr"] * data["nights_stayed"],
                    data["unit_price_inr"],
                )
                data["revenue_inr"] = data["revenue_inr"].fillna(pd.Series(np.round(estimated, 2)))

            med_rev = float(data["revenue_inr"].median())
            leftover_blanks = int(data["revenue_inr"].isna().sum())
            data["revenue_inr"] = data["revenue_inr"].fillna(med_rev)
            add_note(
                f"Resolved {blank_r} missing revenue_inr values"
                f"({leftover_blanks} fell back to median Rs {med_rev:,.2f})."                
            )


            high_cut = float(data["revenue_inr"].quantile(0.99))
            outliers = int(((data["revenue_inr"] < 0.0) | (data["revenue_inr"] > high_cut)).sum())
            data["revenue_inr"] = data["revenue_inr"].clip(lower=0.0, upper=high_cut).round(2)
            add_note(f"Capped {outliers} revenue outliers between Rs 0.00 and Rs {high_cut:,.2f}.")

        for d_col in ["booking_date", "check_in_date"]:
            if d_col in data.columns and np.issubdtype(data[d_col].dtype, np.datetime64):
                data[d_col] = data[d_col].dt.strftime("%Y-%m-%d")

        data.to_csv(out_path, index=False)
        add_note(f"Wrote {len(data)} clean rows to {out_path}")

        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(notes) + "\n")
        print(f"Saved log file to {log_path}")

        return data


if __name__ == "__main__":
     run_cleaner()  