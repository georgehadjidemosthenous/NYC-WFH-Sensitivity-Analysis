import ast
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz


def build_sparse_routing_matrix(
    routes_csv_path: str = "baseline_astar_routes.csv",
    nodes_template_path: str = "node_visit_counts.csv",
    output_npz_path: str = "routing_matrix_R.npz",
    output_od_map_path: str = "od_index_map.csv",
    output_node_map_path: str = "node_index_map.csv",
    wfh_od_path: str = "wfh_adjusted_od_list.csv",
    output_routable_wfh_od_path: str = "wfh_adjusted_od_list_routable.csv",
):
    print("[1/5] Loading route paths and node template...")
    df_routes = pd.read_csv(routes_csv_path)
    df_nodes = pd.read_csv(nodes_template_path)

    # 1. Standardize column name w_tracts -> w_tract
    if "w_tracts" in df_routes.columns:
        df_routes = df_routes.rename(columns={"w_tracts": "w_tract"})

    # Clean tract IDs to 11-digit zero-padded strings
    df_routes["h_tract"] = (
        df_routes["h_tract"].astype(str).str.split(".").str[0].str.zfill(11)
    )
    df_routes["w_tract"] = (
        df_routes["w_tract"].astype(str).str.split(".").str[0].str.zfill(11)
    )

    # Filter for valid routes only
    df_valid = df_routes[df_routes["status"] == "ok"].copy()

    # 2. Build Column Index Mapping (M = 3,399 nodes)
    unique_nodes = df_nodes["node_id"].drop_duplicates().values
    node_to_idx = {node: idx for idx, node in enumerate(unique_nodes)}
    M = len(unique_nodes)

    # Save Node Index Map
    pd.DataFrame({"node_idx": np.arange(M), "node_id": unique_nodes}).to_csv(
        output_node_map_path, index=False
    )

    # 3. Build Row Index Mapping (K = 110,148 OD pairs)
    df_od_pairs = (
        df_valid[["h_tract", "w_tract"]].drop_duplicates().reset_index(drop=True)
    )
    df_od_pairs["od_idx"] = df_od_pairs.index
    K = len(df_od_pairs)

    # Save OD Index Map
    df_od_pairs.to_csv(output_od_map_path, index=False)

    # Keep the WFH demand table aligned to the exact OD rows in R.
    df_wfh = pd.read_csv(wfh_od_path)
    for col in ["h_tract", "w_tract"]:
        df_wfh[col] = (
            df_wfh[col].astype(str).str.split(".").str[0].str.zfill(11)
        )
    df_wfh_aligned = df_od_pairs[["h_tract", "w_tract"]].merge(
        df_wfh, on=["h_tract", "w_tract"], how="left", validate="one_to_one", indicator=True
    )
    missing_mask = df_wfh_aligned["_merge"] != "both"
    if missing_mask.any():
        missing = int(missing_mask.sum())
        raise ValueError(f"{missing:,} routable OD pairs are missing from {wfh_od_path}")
    df_wfh_aligned.drop(columns="_merge").to_csv(output_routable_wfh_od_path, index=False)
    print(
        f"      WFH OD list aligned to routable pairs: {len(df_wfh_aligned):,} rows -> '{output_routable_wfh_od_path}'"
    )

    print(
        f"[2/5] Index mappings established: K = {K:,} OD pairs (rows) | M = {M:,} nodes (cols)"
    )

    # Merge od_idx back onto valid routes
    df_merged = pd.merge(
        df_valid, df_od_pairs, on=["h_tract", "w_tract"], how="inner"
    )

    # Parser for stringified JSON arrays in 'node_sequence'
    def parse_node_list(val):
        if pd.isna(val):
            return []
        if isinstance(val, list):
            return val
        try:
            return json.loads(val)
        except Exception:
            try:
                return ast.literal_eval(val)
            except Exception:
                return []

    print("[3/5] Parsing node_sequence arrays and exploding paths...")
    df_merged["node_list"] = df_merged["node_sequence"].apply(parse_node_list)

    # Explode into (od_idx, node_id) rows
    df_exploded = df_merged[["od_idx", "node_list"]].explode("node_list")
    df_exploded = df_exploded.dropna(subset=["node_list"])

    # Map string node IDs to integer column indices [0 .. M-1]
    df_exploded["node_idx"] = df_exploded["node_list"].map(node_to_idx)
    df_exploded = df_exploded.dropna(subset=["node_idx"])

    # 4. Build SciPy CSR Matrix
    print("[4/5] Assembling SciPy CSR Matrix R...")
    rows = df_exploded["od_idx"].values.astype(np.int32)
    cols = df_exploded["node_idx"].values.astype(np.int32) 
    data = np.ones(len(df_exploded), dtype=np.float32)

    R = csr_matrix((data, (rows, cols)), shape=(K, M), dtype=np.float32)

    # Force binary indicator (1.0 if visited, 0.0 otherwise)
    R.data = np.ones_like(R.data)

    # 5. Export artifacts
    save_npz(output_npz_path, R)
    print(f"[5/5] SUCCESS: Matrix R exported to '{output_npz_path}'")
    print(f"      Dimensions: {R.shape}")
    print(f"      Non-zero entries: {R.nnz:,}")
    print(
        f"      RAM footprint: {R.data.nbytes / (1024**2):.2f} MB (Sparsity: {100 * (1 - R.nnz / (K * M)):.2f}%)"
    )

    return R, df_od_pairs, unique_nodes


if __name__ == "__main__":
    R, od_map, node_map = build_sparse_routing_matrix(
        routes_csv_path="baseline_astar_routes.csv",
        nodes_template_path="node_visit_counts.csv",
    )
