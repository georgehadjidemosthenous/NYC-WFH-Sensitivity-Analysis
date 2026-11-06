import pandas as pd 
import numpy as np
from scipy.sparse import load_npz 
import matplotlib.pyplot as plt
import seaborn as sns


def montecarlo_analysis(iterations:int, u_max:float, drop_threshold:float) -> pd.DataFrame:
    #monte carlo simulation to calculate the sensitivity index of the nodes visited in a scenario compared to a baseline
    
    print("Loading sparse matrix and lookup tables...")
    R = load_npz("routing_matrix_R.npz")  # Shape: (106932, 3398)
    od_map = pd.read_csv("od_index_map.csv")  # Shape: (106932, 3)
    node_map = pd.read_csv("node_index_map.csv")  # Shape: (3398, 2)
    df_od = pd.read_csv("wfh_adjusted_od_list_routable.csv")

    # 1. Standardize tract IDs to 11-digit zero-padded strings
    od_map["h_tract"] = od_map["h_tract"].astype(str).str.zfill(11)
    od_map["w_tract"] = od_map["w_tract"].astype(str).str.zfill(11)
    df_od["h_tract"] = df_od["h_tract"].astype(str).str.zfill(11)
    df_od["w_tract"] = df_od["w_tract"].astype(str).str.zfill(11)

    # 2. Filter df_od (110,148) down to match od_map / R (106,932) in exact row order
    df = pd.merge(od_map, df_od, on=["h_tract", "w_tract"], how="left")
    if len(df) != R.shape[0]:
        raise ValueError(
            f"OD demand rows ({len(df):,}) do not match routing matrix rows ({R.shape[0]:,})"
        )
    if df[["SI01", "SI02", "SI03", "wfh_rate", "transit_rate"]].isna().any().any():
        raise ValueError("Some routable OD pairs are missing WFH demand values")

    # 3. Extract vectors (Exact Length: 106,932)
    s_base = (df["S000_wfh_sector_adjusted"].fillna(0.0).values.astype(np.float32))

    si01 = df["SI01"].fillna(0.0).values.astype(np.float32)
    si02 = df["SI02"].fillna(0.0).values.astype(np.float32)
    si03 = df["SI03"].fillna(0.0).values.astype(np.float32)
    wfh_base = df["wfh_rate"].fillna(0.0).values.astype(np.float32)
    transit_rate = df["transit_rate"].fillna(0.80).values.astype(np.float32)

    si_essential = si01 + si02  # Essential workers (SI01 + SI02)
    
    # Matrix product now matches perfectly: (110148,) @ (110148, 3399)
    v_base = s_base @ R

    print(f"Running {iterations:,} Monte Carlo simulations...")

    np.random.seed(45)  # For reproducibility
    m_nodes = R.shape[1]
    sim_volumes = np.zeros((iterations, m_nodes))


    for i in range(iterations):
        # Draw random tract WFH rates [wfh_base, U_max] and day factor
        r_sim = np.random.uniform(low=wfh_base, high=u_max)
        beta_d = np.random.uniform(0.70, 1.45) #simulations for day of the week effect on transit ridership (0.70 = low ridership, 1.45 = high ridership)

        r_effective = np.clip(r_sim * beta_d, 0.0, 1.0)

        # Compute scenario demand vector S_sim 
        s_sim = (si_essential + si03 * (1.0 - r_effective)) * transit_rate

        # Sparse matrix dot product: (1 x 110,148) @ (110,148 x 3,399) -> (1 x 3,399)
        sim_volumes[i, :] = s_sim @ R

    # 5. Vulnerability Risk Analysis
    prob_drop = (sim_volumes < (v_base * drop_threshold)).mean(axis=0) #checks for every simulation if the volume is below the threshlold set 

    results = pd.DataFrame(
        {
            "node_id": node_map["node_id"],
            "baseline_volume": np.round(v_base, 1),
            "sim_mean_volume": np.round(sim_volumes.mean(axis=0), 1),
            "prob_drop_50pct(%)": np.round(prob_drop, 4)*100, #probability of a volume drop below the threshold
            "vulnerable_flag": prob_drop > 0.20, #if the probability of a volume drop below the threshold is greater than 20% then the node is considered vulnerable
            "Difference": np.abs(np.round(sim_volumes.mean(axis=0) - v_base, 1)),
        }
    ).sort_values("Difference", ascending=False)

    results.to_csv("vulnerable_nodes_report.csv", index=False)
    print("Done! Results written to 'vulnerable_nodes_report.csv'.")
    print(results.head(10).to_string(index=False))

    return results



def plot_results(results: pd.DataFrame):
    plt.figure(figsize=(12, 6))
    vulnerable = results["vulnerable_flag"]

    plt.scatter(
            data=results.loc[vulnerable],
            x="Difference",
            y="prob_drop_50pct(%)",
            color="red",
            alpha=0.6,
            label="Vulnerable to Structural Risk",
        )
    plt.scatter(
        data=results.loc[~vulnerable],
        x="Difference",
        y="prob_drop_50pct(%)",
        color="blue",
        alpha=0.6,
        label="Vulnerable to Revenue Risk",
    )
    plt.xlabel("Difference in Volume (Simulated Mean - Baseline)")
    plt.ylabel("Probability of Volume Drop Below Threshold (%)")
    plt.title("Vulnerability Analysis of NYC Public Transit Nodes")
    plt.axhline(y=20, color='gray', linestyle='--')
    plt.axvline(x=8000, color='gray', linestyle='--')
    plt.legend()
    plt.grid(True)
    plt.show()



def main():
    print("==================================================")
    print(" NYC Public Transit Monte Carlo Vulnerability Model")
    print("==================================================")

    results = montecarlo_analysis(iterations=1000, u_max=0.75, drop_threshold=0.50)

    vulnerable_nodes = results["vulnerable_flag"].sum()
    total_nodes = len(results)

    print("\n--------------------------------------------------")
    print(f"Flagged {vulnerable_nodes:,} / {total_nodes:,} nodes as highly vulnerable, (>50% volume drop risk for more than 20% of simulations).")
    print("==================================================")
    plot_results(results = results)

if __name__ == "__main__":
    main()
    
 


