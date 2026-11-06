import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt




def manhattanTracts(shapefile: str, county_fp: str, lat_threshold: float):
    
#our goal is to filter the census that are located south of 59st    
    ny_tracts = gpd.read_file(shapefile)
    
    
    ny_tracts["GEOID"] = (ny_tracts["GEOID"].astype(str).str.strip().str.zfill(11))
    manh_tracts = ny_tracts[ ny_tracts["GEOID"].str.startswith(county_fp)].copy()

    # Calculate centroids in NYC State Plane (EPSG:2263) for accuracy, then convert to Lat/Lon (EPSG:4326)
    manh_tracts["centroid_lat"] = (manh_tracts.to_crs(epsg=2263).geometry.centroid.to_crs(epsg=4326).y)
    
    cbd_tracts = manh_tracts[manh_tracts["centroid_lat"]<=lat_threshold] #selecting all census tracts south of 59th st
    cbd_tract_ids = set(cbd_tracts["GEOID"])
    
    print(f"Identified {len(cbd_tract_ids)} destination tracts in Manhattan CBD.")
    return cbd_tract_ids

def cleanload(lodescsv, brklnfips, cbd_tract_ids):

    # Load raw file
    lodes_df = pd.read_csv(lodescsv,dtype={"w_geocode": str, "h_geocode": str, "S000": float},usecols=["w_geocode", "h_geocode", "S000"],)

    # Clean geocodes: strip quotes/whitespace, remove trailing '.0', and pad to 15 digits
    def sanitize_geocode(series):
        return (series.astype(str).str.replace('"', "", regex=False).str.replace(r"\.0$", "", regex=True).str.strip().str.zfill(15))
        

    lodes_df["h_geocode"] = sanitize_geocode(lodes_df["h_geocode"])
    lodes_df["w_geocode"] = sanitize_geocode(lodes_df["w_geocode"])

    # Extract 11-digit Census Tract IDs (State 2 + County 3 + Tract 6)
    lodes_df["h_tract"] = lodes_df["h_geocode"].str[:11]
    lodes_df["w_tract"] = lodes_df["w_geocode"].str[:11]

    # Target search values
    brklnfips_str = str(brklnfips).strip()  # "36047"
    cbd_tract_ids_str = {str(tid).strip().zfill(11) for tid in cbd_tract_ids}

    # Filters
    # 1. Check if the 15-digit h_geocode starts with the 5-digit Brooklyn FIPS "36047"
    mask_origin = lodes_df["h_geocode"].str.startswith(brklnfips_str)

    # 2. Check if the 11-digit w_tract is in the CBD destination set
    mask_dest = lodes_df["w_tract"].isin(cbd_tract_ids_str)

    print(f"[Check] Rows matching Brooklyn origin ({brklnfips_str}): {mask_origin.sum():,}")
    print(f"[Check] Rows matching CBD destination tracts: {mask_dest.sum():,}")

    filtered_df = lodes_df[mask_origin & mask_dest].copy()
    print(f"Matched {len(filtered_df):,} block-level trip connections.")


    return filtered_df

def visualize_od_map(filtered_df: pd.DataFrame, shapefile: str, title: str = "Brooklyn to Manhattan CBD Commute Flows"):
    if filtered_df.empty:
        print("      [ERROR] Matrix data is empty. Cannot visualize.")
        return

    tracts = gpd.read_file(shapefile)
    tracts["GEOID"] = tracts["GEOID"].astype(str).str.strip().str.zfill(11)

    # Use a local projected CRS to calculate tract centroids accurately, then
    # convert those centroids to longitude and latitude for plotting.
    borough_tracts = tracts[tracts["GEOID"].str.startswith(("36047", "36061"))].copy()
    projected = borough_tracts.to_crs(epsg=2263)
    centroids = projected.geometry.centroid.to_crs(epsg=4326)
    borough_tracts["longitude"] = centroids.x.to_numpy()
    borough_tracts["latitude"] = centroids.y.to_numpy()

    coords = borough_tracts.set_index("GEOID")[["longitude", "latitude"]]
    flows = filtered_df.groupby(["h_tract", "w_tract"], as_index=False)["S000"].sum()
    flows = flows.rename(columns={"h_tract": "origin", "w_tract": "destination", "S000": "trips"})
    flows = flows.join(coords.add_prefix("origin_").rename_axis("origin"), on="origin")
    flows = flows.join(coords.add_prefix("destination_").rename_axis("destination"), on="destination")
    flows = flows.dropna(subset=["origin_longitude", "destination_longitude"])

    if flows.empty:
        print("      [ERROR] No flow tracts matched the shapefile GEOIDs.")
        return

    # Draw the busiest routes to keep the map legible; show all tract centroids.
    top_flows = flows.nlargest(150, "trips")
    max_trips = top_flows["trips"].max()
    fig, ax = plt.subplots(figsize=(10, 10))
    borough_tracts.to_crs(epsg=4326).boundary.plot(ax=ax, color="#646262", linewidth=0.4)

    for _, flow in top_flows.iterrows():
        ax.plot(
            [flow["origin_longitude"], flow["destination_longitude"]],
            [flow["origin_latitude"], flow["destination_latitude"]],
            color="#2563eb",
            alpha=0.10 + 0.45 * flow["trips"] / max_trips,
            linewidth=0.4 + 2.0 * flow["trips"] / max_trips,
            zorder=2,
        )

    origin_totals = flows.groupby("origin")["trips"].sum()
    destination_totals = flows.groupby("destination")["trips"].sum()
    origin_points = coords.loc[coords.index.intersection(origin_totals.index)]
    destination_points = coords.loc[coords.index.intersection(destination_totals.index)]
    ax.scatter(origin_points["longitude"], origin_points["latitude"], s=15, color="#f97316", label="Brooklyn origins", zorder=3)
    ax.scatter(destination_points["longitude"], destination_points["latitude"], s=18, color="#16a34a", label="CBD destinations", zorder=4)

    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="best")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()




def build_od_matrices(filtered_df: pd.DataFrame):
    
   if filtered_df.empty:
        print("      [ERROR] Filtered data is empty.")
        return pd.DataFrame()

   matrix = (filtered_df.groupby(["h_tract", "w_tract"])["S000"].sum().unstack(fill_value=0))
   matrix.loc["Total Di"] = matrix.sum(axis=0)  # sums up all trips for each destination 
   matrix.loc[:, "Total, Oj"] = matrix.sum(axis=1)    # sums up all trips for each origin
   matrix.index.name = "Origin_census/Destination_census"
   
   
   return matrix


def build_complete_od_list(filtered_df: pd.DataFrame, matrix_df: pd.DataFrame):
    """Return one baseline S000 record for every tract pair, including zeros."""
    origins = matrix_df.index[matrix_df.index != "Total Di"]
    destinations = matrix_df.columns[matrix_df.columns != "Total, Oj"]
    full_index = pd.MultiIndex.from_product(
        [origins, destinations], names=["h_tract", "w_tract"]
    )
    flows = filtered_df.groupby(["h_tract", "w_tract"])["S000"].sum()
    return (
        flows.reindex(full_index, fill_value=0)
        .rename("S000")
        .reset_index()
    )

    


def main():
    
    lodescsv = "ny_od_main_JT01_2023.csv"
    shapefile = "tl_2023_36_tract.shp"

    brklnfips = "36047" #fip code for broolkyn county
    manhtfips = "36061" #fip code for manhattan county
    lat59st = 40.764 #Latitude of the study area 
      
    
    cbd_tract_ids = manhattanTracts(shapefile, manhtfips, lat59st)
    # Step 2: Extract & filter OD data
    filtered_df = cleanload(lodescsv, brklnfips, cbd_tract_ids)
    # Step 3: Aggregate matrices
    matrix_df = build_od_matrices(filtered_df)
    visualize_od_map(filtered_df, shapefile, title="Brooklyn to Manhattan CBD Commute Flows")


    if not matrix_df.empty:
        baseline_list = build_complete_od_list(filtered_df, matrix_df)
        baseline_list.to_csv("baseline_od_list.csv", index=False)
        matrix_df.to_csv("baseline_od_matrix.csv")
        print("\n")
        print("SUCCESSFULLY GENERATED BASELINE MATRICES\n")
        print(f"Brooklyn Origin Tracts (Rows)       : {matrix_df.shape[0]}")
        print(f"Manhattan CBD Destination Tracts (Columns) : {matrix_df.shape[1]}")
        print(f"Complete tract-pair list rows       : {len(baseline_list):,}")
        print(f"Total Daily Brooklyn -> CBD Commuters: {matrix_df.loc['Total Di', 'Total, Oj']:,.0f}")
     

if __name__ == "__main__":
    main()
    
    
    
    
    
    
    


