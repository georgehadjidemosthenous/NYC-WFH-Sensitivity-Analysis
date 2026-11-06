import geopandas as gpd
import pandas as pd



# Step 1: Destination Tracts (Manhattan CBD South of 59th St)
def get_cbd_tracts(shapefile_path, lat_threshold=40.764):
    print("[1/4] Filtering Manhattan CBD tracts...")
    ny_tracts = gpd.read_file(shapefile_path)

    ny_tracts["GEOID"] = (
        ny_tracts["GEOID"]
        .astype(str)
        .str.replace('"', "", regex=False)
        .str.strip()
        .str.zfill(11)
    )

    manh_tracts = ny_tracts[
        ny_tracts["GEOID"].str.startswith("36061")
    ].copy()
    manh_tracts["centroid_lat"] = (
        manh_tracts.to_crs(epsg=2263).geometry.centroid.to_crs(epsg=4326).y
    )

    cbd_tracts = manh_tracts[manh_tracts["centroid_lat"] <= lat_threshold]
    return set(cbd_tracts["GEOID"])



# Step 2: Read Local ACS B08301 CSV & Compute WFH Rate (r_i)
def load_local_b08301_csv(b08301_csv_path):
    print(f"[2/4] Reading local ACS B08301 CSV file: {b08301_csv_path}...")

    # Load raw CSV. census.gov CSVs often have descriptive headers in row 1
    df_raw = pd.read_csv(b08301_csv_path, low_memory=False)
    

    # Handle standard data.census.gov double-header format if present
    if "GEO_ID" in df_raw.columns:
        # Filter out metadata row if present
        df_clean = df_raw[df_raw["GEO_ID"] != "Geography"].copy()
        geoid_col = "GEO_ID"
    else:
        df_clean = df_raw.copy()
        geoid_col = df_clean.columns[0]

    # Extract 11-digit Census Tract ID (last 11 digits of GEO_ID string e.g., '1400000US36047000100')
    df_clean["h_tract"] = df_clean[geoid_col].astype(str).str[-11:]

    # Locate total workers column (B08301_001E) and WFH column (B08301_021E)
    total_col = [c for c in df_clean.columns if "B08301_001E" in c][0]
    wfh_col = [c for c in df_clean.columns if "B08301_021E" in c][0]
    transit_col = [ c for c in df_clean.columns if "B08301_010E" in c][0]

    df_clean["total_workers"] = pd.to_numeric(df_clean[total_col], errors="coerce").fillna(0)
    df_clean["wfh_workers"] = pd.to_numeric(df_clean[wfh_col], errors="coerce").fillna(0)
    df_clean["transit_workers"] = pd.to_numeric(df_clean[transit_col], errors="coerce").fillna(0)

    # Compute tract-level WFH rate r_i = WFH / Total
    # Compute public transit share for each Brooklyn tract
    df_clean["wfh_rate"] = 0.0
    valid_mask = df_clean["total_workers"] > 0
    df_clean.loc[valid_mask, "wfh_rate"] = (df_clean.loc[valid_mask, "wfh_workers"]/ df_clean.loc[valid_mask, "total_workers"])

    df_clean["transit_rate"] = 0.0
    df_clean.loc[valid_mask, "transit_rate"] = (df_clean.loc[valid_mask, "transit_workers"]/ (df_clean.loc[valid_mask, "total_workers"] - df_clean.loc[valid_mask, "wfh_workers"]))

    df_wfh = df_clean[["h_tract", "wfh_rate", "transit_rate"]].drop_duplicates(subset=["h_tract"])
    
    print(f"      Parsed WFH rates for {len(df_wfh):,} Brooklyn origin tracts.")
    print(f"      Average Brooklyn Tract WFH Rate (r_i): {df_wfh['wfh_rate'].mean():.2%}")
    print(f"      Average Brooklyn Tract Transit Rate (μ_i): {df_wfh['transit_rate'].mean():.2%}")

    return df_wfh



# Step 3: Load LODES & Apply Sector Discounting
def main():
    # File Paths
    shapefile = "tl_2023_36_tract.shp"
    lodescsv = "ny_od_main_JT00_2023.csv"
    b08301_csv = "ACSDT5Y2024.B08301-Data.csv"  # Set to your local file name

    brklnfips = "36047"

    # 1. CBD Destination Tracts
    cbd_tract_ids = get_cbd_tracts(shapefile)

    # 2. Origin Tract WFH Rates (r_i)
    df_wfh = load_local_b08301_csv(b08301_csv)

    # 3. Load LODES OD
    print("[3/4] Processing LODES OD Main File...")
    cols = ["w_geocode", "h_geocode", "S000", "SI01", "SI02", "SI03"]
    lodes_df = pd.read_csv(
        lodescsv,
        dtype={
            "w_geocode": str,
            "h_geocode": str,
            "S000": float,
            "SI01": float,
            "SI02": float,
            "SI03": float,
        },
        usecols=cols,
    )

    # Clean 15-digit geocodes
    for col in ["h_geocode", "w_geocode"]:
        lodes_df[col] = (
            lodes_df[col]
            .astype(str)
            .str.replace('"', "", regex=False)
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
            .str.zfill(15)
        )

    lodes_df["h_county"] = lodes_df["h_geocode"].str[:5]
    lodes_df["h_tract"] = lodes_df["h_geocode"].str[:11]
    lodes_df["w_tract"] = lodes_df["w_geocode"].str[:11]

    # Filter Brooklyn -> CBD
    mask_origin = lodes_df["h_county"] == brklnfips
    mask_dest = lodes_df["w_tract"].isin(cbd_tract_ids)
    filtered_df = lodes_df[mask_origin & mask_dest].copy()

    # Aggregate to Tract Level
    df_od = (
        filtered_df.groupby(["h_tract", "w_tract"])[
            ["S000", "SI01", "SI02", "SI03"]
        ]
        .sum()
        .reset_index()
    )

    # 4. Merge WFH rates and calculate adjusted flows
    print("[4/4] Calculating Sector-Targeted In-Person Flow Matrix...")
    merged_df = pd.merge(df_od, df_wfh, on="h_tract", how="left")
    merged_df["wfh_rate"] = merged_df["wfh_rate"].fillna(0.25)
    merged_df["transit_rate"] = merged_df["transit_rate"].fillna(0.25)

    # Math: (SI01 (100%) + SI02 (100%) + SI03 * (1 - r_i))*μ_i
    merged_df["S000_wfh_sector_adjusted"] = ((merged_df["SI01"] + merged_df["SI02"]) + (merged_df["SI03"] * (1 - merged_df["wfh_rate"])))* merged_df["transit_rate"]

    # 5. Pivot into final 804 x 137 Matrix
    matrix_baseline = merged_df.pivot(index="h_tract", columns="w_tract", values="S000").fillna(0)
    matrix_wfh = merged_df.pivot(index="h_tract", columns="w_tract", values="S000_wfh_sector_adjusted").fillna(0)

    # Expand the list to the same complete tract grid as the matrices so that
    # pairs with no LODES records are present with zero flow.
    all_pairs = pd.MultiIndex.from_product(
        [matrix_wfh.index, matrix_wfh.columns], names=["h_tract", "w_tract"]
    ).to_frame(index=False)
    list_wfh = all_pairs.merge(
        merged_df,
        on=["h_tract", "w_tract"],
        how="left",
        validate="one_to_one",
    )
    zero_cols = [
        "S000", "SI01", "SI02", "SI03", "S000_wfh_sector_adjusted"
    ]
    list_wfh[zero_cols] = list_wfh[zero_cols].fillna(0)
    # Keep tract-level rates where available, with the same fallback used above.
    list_wfh["wfh_rate"] = list_wfh["wfh_rate"].fillna(0.25)
    list_wfh["transit_rate"] = list_wfh["transit_rate"].fillna(0.25)
    print(list_wfh.shape)

    # Export
    matrix_wfh.to_csv("wfh_adjusted_od_matrix.csv")
    list_wfh.to_csv("wfh_adjusted_od_list.csv", index=False)

   
    print("SUCCESSFULLY GENERATED MATRIX FROM LOCAL CSV")
    print(f"Matrix Shape                     : {matrix_wfh.shape}")
    print(f"Baseline Commuters (LODES 2023)  : {matrix_baseline.values.sum():,.0f}")
    print(f"WFH-Adjusted In-Person Commuters : {matrix_wfh.values.sum():,.0f}")


if __name__ == "__main__":
    main()
