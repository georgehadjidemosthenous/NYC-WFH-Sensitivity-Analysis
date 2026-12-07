import io
import datetime
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd

ENDPOINT = "https://data.ny.gov/resource/5wq4-mkjj.csv"
OUTPUT_FILE = "mta_fall2026_am_peak.csv"

SELECT_COLS = (
    "transit_timestamp, station_complex_id, station_complex, "
    "borough, payment_method, fare_class_category, "
    "ridership, transfers, latitude, longitude"
)

BASE_FILTERS = (
    "date_extract_hh(transit_timestamp) BETWEEN 6 AND 9 "
    "AND transit_mode = 'subway' "
    "AND borough IN ('Brooklyn', 'Manhattan') "
    "AND fare_class_category IN ("
    "'OMNY - Full Fare', 'OMNY - Fair Fare', 'OMNY - Other', "
    "'Metrocard - Full Fare', 'Metrocard - Fair Fare', 'Metrocard - Other'"
    ")"
)


def make_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=4,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


session = make_session()
start_date = datetime.date(2026, 9, 14)
end_date_exclusive = datetime.date(2026, 11, 14)  # Includes all of Nov 13, 2026

chunks = []
cur = start_date
while cur < end_date_exclusive:
    nxt = min(cur + datetime.timedelta(days=7), end_date_exclusive)
    where_clause = (
        f"transit_timestamp >= '{cur.isoformat()}T00:00:00' "
        f"AND transit_timestamp < '{nxt.isoformat()}T00:00:00' "
        f"AND {BASE_FILTERS}"
    )

    params = {
        "$select": SELECT_COLS,
        "$where": where_clause,
        "$limit": 100000,
    }
    resp = session.get(ENDPOINT, params=params, timeout=(15, 180))
    resp.raise_for_status()

    df_week = pd.read_csv(io.StringIO(resp.text))
    chunks.append(df_week)
    print(f"Downloaded {cur} to {nxt - datetime.timedelta(days=1)}: {len(df_week):,} rows")
    cur = nxt

df = pd.concat(chunks, ignore_index=True).drop_duplicates()

# Enforce AM Peak (6:00 AM - 9:59 AM) and drop Fall 2026 weekday holidays
df["ts"] = pd.to_datetime(df["transit_timestamp"])
holidays_2026 = {
    datetime.date(2026, 11, 3),   # Election Day (Tue)
    datetime.date(2026, 11, 11),  # Veterans Day (Wed)
}

df_am = df[
    df["ts"].dt.hour.between(6, 9) &
    (~df["ts"].dt.date.isin(holidays_2026))
].drop(columns=["ts"])

df_am.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved {len(df_am):,} unique AM-peak rows to {OUTPUT_FILE}")
print("Date range:", df_am["transit_timestamp"].min(), "to", df_am["transit_timestamp"].max())
print("Hours present:", sorted(pd.to_datetime(df_am["transit_timestamp"]).dt.hour.unique().tolist()))
print("Fare classes:", df_am["fare_class_category"].unique().tolist())