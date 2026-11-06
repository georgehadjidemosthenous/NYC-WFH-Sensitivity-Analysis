import pandas as pd
import json 
import time


start_time = time.perf_counter()

def nodes_visited(nods_visit: str, choosen_od_matrix: str, astar_routes: str, nodes_od_counter: str) -> pd.DataFrame:
     #for the chosen od matrix how many times was each node visited

    print("Loading node visit counts, OD matrix, and A* routes...")     

    nodes_count = pd.read_csv(nods_visit)
    routes = pd.read_csv(astar_routes)
    od_matrix = pd.read_csv(choosen_od_matrix, index_col=0)

    #map each node id to its row in the nodes_count dataframe
    node_to_row = {node_id:row for row, node_id in enumerate(nodes_count["node_id"])} 
    visit_counts = pd.to_numeric(nodes_count["visit_count"]).to_numpy(copy=True)
    #converts the visit_count column to a numpy array of numbers
    route_paths = routes["node_sequence"].to_numpy()


    for i in range((od_matrix.shape[0])-1): #804 rows, brooklyn census tracts
        for j in range((od_matrix.shape[1])-1): #137 columns, manhattan census tracts

            route_row = i * ((od_matrix.shape[1])-1) + j #break the routes csv file into 804 patches of 137 rows

            if od_matrix.iloc[i,j] > 0.0 and routes.iloc[route_row]["status"] == "ok": #if there people commuting and if the A* algorithm found a route between the two census tracts
                nodes = json.loads(route_paths[route_row]) #convert the string into a list of nodes
                counter = od_matrix.iloc[i,j] #how many people are commuting from the origin to the destination

                #loops through the dictionary of nodes and updates the visit count for each node in the route
                for node in nodes:
                    row = node_to_row.get(node)
                    if row is not None:
                        visit_counts[row] += counter
                    
    #replace the visit_count column in the nodes_count dataframe with the updated visit counts
    nodes_count["visit_count"] = visit_counts
    #nodes_count.to_csv(nodes_od_counter, index=False)

    return nodes_count #return the dataframe with the visit count of each node


def main():

    print("Calculating how many times each node was visited for the chosen OD matrix...")
    nods_visit = "node_visit_counts.csv"
    choosen_od_matrix = "baseline_od_matrix.csv"
    astar_routes = "baseline_astar_routes.csv"
    nodes_od_counter = "nodes_od_counter.csv"


    nodes_visited(nods_visit, choosen_od_matrix, astar_routes, nodes_od_counter)
    end_time = time.perf_counter()
    execution_time = end_time - start_time

    print(f"Execution time: {execution_time:.4f} seconds")

if __name__ == "__main__":
    main()

            





    



     
     
    