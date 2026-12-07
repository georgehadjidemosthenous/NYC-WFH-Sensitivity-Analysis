import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

INPUT_FILE = "mta_fall2026_am_peak.csv"
OUTPUT_FILE = "mta_empirical_wfh_vulnerability.csv"

# 1. Load the clean Fall 2026 AM-peak dataset
df = pd.read_csv(INPUT_FILE)
df["ts"] = pd.to_datetime(df["transit_timestamp"])
df["date"] = df["ts"].dt.date

# 2. STAGE 2: Sum hourly entries (6:00-9:59 AM) across working-age fare classes
#    into a single daily AM total per station complex
daily_am = (
    df.groupby(["station_complex_id", "date"], as_index=False)["ridership"]
    .sum()
)
daily_am["dow"] = pd.to_datetime(daily_am["date"]).dt.dayofweek  # Mon=0 ... Sun=6

# Compute station-level medians for Tue-Thu (1, 2, 3) and Friday (4)
tue_thu_med = (
    daily_am[daily_am["dow"].isin([1, 2, 3])]
    .groupby("station_complex_id")["ridership"]
    .median()
    .rename("median_am_ridership_tue_thu")
)

fri_med = (
    daily_am[daily_am["dow"] == 4]
    .groupby("station_complex_id")["ridership"]
    .median()
    .rename("median_am_ridership_fri")
)


# Extract station metadata and clean median coordinates
station_meta = df.groupby("station_complex_id", as_index=True).agg(
    station_complex=("station_complex", "first"),
    borough=("borough", "first"),
    longitude=("longitude", "median"),
    latitude=("latitude", "median"),
)

# 3. STAGE 3: Compute empirical WFH drop (%) and flag stations with Delta > 35%
summary = station_meta.join([tue_thu_med, fri_med])
summary["median_am_ridership_fri"] = summary["median_am_ridership_fri"].fillna(0)
summary["median_diff"] = summary["median_am_ridership_tue_thu"] - summary["median_am_ridership_fri"]
summary["delta_wfh_pct"] = np.where(
    summary["median_am_ridership_tue_thu"] > 0,
    (
        (summary["median_am_ridership_tue_thu"] - summary["median_am_ridership_fri"])
        / summary["median_am_ridership_tue_thu"]
    )
    * 100.0,
    np.nan,
)

summary["wfh_vulnerable_flag"] = summary["delta_wfh_pct"] > 35.0

# 4. Order columns cleanly, round decimals, and export to CSV
output_cols = [
    "station_complex",
    "borough",
    "median_am_ridership_tue_thu",
    "median_am_ridership_fri",
    "delta_wfh_pct",
    "wfh_vulnerable_flag",
    "median_diff",
    "longitude",
    "latitude",
]

final_df = (
    summary[output_cols]
    .dropna(subset=["median_am_ridership_tue_thu"])
    .round(
        {
            "median_am_ridership_tue_thu": 1,
            "median_am_ridership_fri": 1,
            "delta_wfh_pct": 2,
            "median_diff": 1,
            "longitude": 6,
            "latitude": 6,
        }
    )
    .sort_values("delta_wfh_pct", ascending=False)
)

#final_df.to_csv(OUTPUT_FILE, index=True)

# 5. Print summary diagnostics
n_total = len(final_df)
n_vuln = int(final_df["wfh_vulnerable_flag"].sum())
print(f"Saved {n_total} station complexes to {OUTPUT_FILE}")
print(f"WFH-Vulnerable Complexes (Delta > 35%): {n_vuln} / {n_total} ({n_vuln / n_total:.1%})")
print("\nBreakdown by Borough:")
print(
    final_df.groupby("borough").agg(
        total_complexes=("wfh_vulnerable_flag", "count"),
        vulnerable_complexes=("wfh_vulnerable_flag", "sum"),
        median_delta_wfh_pct=("delta_wfh_pct", "median"),
        median_absolute_diff=("median_diff", "median"),
    )
)
print("\nTop 10 Highest Empirical WFH Drop Complexes:")
print(final_df.head(10).to_string())

plt.figure(figsize=(10, 6))
vulnerable = final_df["wfh_vulnerable_flag"]

plt.scatter(
            data=final_df.loc[vulnerable],
            x="median_diff",
            y="delta_wfh_pct",
            color="red",
            alpha=0.6,
            label="Vulnerable to Structural Risk",
        )
plt.scatter(
        data=final_df.loc[~vulnerable],
        x="median_diff",
        y="delta_wfh_pct",
        color="blue",
        alpha=0.6,
        label="Vulnerable to Revenue Risk",
    )
plt.xlabel("Difference in Volume")
plt.ylabel("Volume Drop Below Threshold (%)")
plt.title("Vulnerability Analysis of NYC Public Transit Nodes")
plt.gca().xaxis.set_major_locator(MultipleLocator(1000))
plt.axhline(y=35, color='gray', linestyle='--')
plt.axvline(x=final_df["median_diff"].quantile(0.90), color='gray', linestyle='--')
plt.xlim(left=0)
plt.ylim(bottom=0)
plt.legend()
plt.grid(True)
plt.show()