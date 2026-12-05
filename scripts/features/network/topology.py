import networkx as nx
import numpy as np
from scipy.stats import entropy
from scipy.sparse.csgraph import shortest_path
from collections import Counter


# ==========================================
# 1. GRAPH BUILDER
# ==========================================

def build_G(nodes, edges):
    G = nx.DiGraph()

    # Directed graph, adds nodes, edges, from list of dictionaries
    for node in nodes:
        G.add_node(node["id"], **{k: v for k, v in node.items() if k != "id"}) # unpacks dictionary into keyword arguments

    for edge in edges:
        G.add_edge(edge["source"], edge["target"], **{
            k: v for k, v in edge.items()
            if k not in ("source", "target")
        })

    # Separates node types
    pieces = [n for n, d in G.nodes(data=True)
              if d.get("node_type") == "piece"]
    squares = [n for n, d in G.nodes(data=True)
               if d.get("node_type") == "square"]

    # Validation checks
    if len(squares) != 64:
        raise ValueError("Graph must contain exactly 64 square nodes.")
    if len(pieces) < 2:
        raise ValueError("Missing piece nodes in graph.")
    if len(pieces) + len(squares) != len(G):
        raise ValueError("Graph contains unclassified nodes.")

    return G

# Active graph (removes isolated nodes), undirected
def get_active_G(G):
    active_G = G.to_undirected()
    active_G.remove_nodes_from(list(nx.isolates(active_G)))
    return active_G


# ==========================================
# 2. INFLUENCE METRICS
# ==========================================

# ==========================================
# Density and Entropy
def calc_influence_metrics(G):

    pieces = [n for n, d in G.nodes(data=True)
              if d.get("node_type") == "piece"]

    degrees = np.array([
        sum(d.get("type") == "influence" # excluding 'occupied_by' edges
        for _, _, d in G.out_edges(piece, data=True)) for piece in pieces
    ])

    n = len(pieces)
    total = degrees.sum()
    density = total / (n * 64) if n else np.nan # custom chess normalisation of network density

    if n <= 1 or total == 0:
        influence_entropy = 0.0
    else:
        probabilities = degrees[degrees > 0] / total 
        # Shannon Entropy
        influence_entropy = entropy(probabilities, base=2) / np.log2(n)

    return density, influence_entropy

# Density/Entropy for specific player
def player_influence_metrics(pieces, influence):
    # Original player-side density and entropy, including zero-degree pieces
    degrees = Counter(e['source'] for e in influence)
    n, m = len(pieces), len(influence)
    p = np.array(list(degrees.values()), dtype=float) / m if m else np.array([])
    return {
        'influence_density': m / (64*n) if n else np.nan,
        'influence_entropy': -np.sum(p*np.log2(p))/np.log2(n) if n > 1 and m else 0.,
    }

# efficiency, helper function for fragility
def efficiency_from_distances(D, original_n):
    if original_n < 2:
        return 0.0

    inverse = np.divide(
        1.0, D,
        out=np.zeros_like(D),
        where=np.isfinite(D) & (D > 0)
    )

    return inverse.sum() / (original_n * (original_n - 1))

def calc_structural_metrics(active_G, betweenness):

    nodes = list(active_G.nodes())
    n = len(nodes)  # So active nodes

    if n < 2:
        return (np.nan,) * 5
     
    # ==========================================
    # PATH LENGTHS
    A = nx.to_numpy_array(active_G, nodelist=nodes, weight=None, dtype=float) # Adjacency matrix (unweighted)
    D = shortest_path(A, method="FW", directed=False, unweighted=True) # Floyd-Warshall

    # Identify largest connected component (LCC)
    largest_cc = max(nx.connected_components(active_G), key=len)
    lcc_fraction = len(largest_cc) / n

    # Extract shortest-path distances within the LCC
    node_index = {node: i for i, node in enumerate(nodes)}
    indices = [node_index[node] for node in largest_cc]

    D_lcc = D[np.ix_(indices, indices)]
    m = len(indices)

    # Average and maximum shortest-path distances within LCC
    avg_path = D_lcc.sum() / (m * (m - 1)) if m > 1 else 0.0
    diameter = D_lcc.max()
 
    # ==========================================
    # FRAGILITY

    # Global efficiency across all active nodes
    global_efficiency = efficiency_from_distances(D, n)

    # Fragility: remove highest-betweenness nodes one at a time.
    fragility = np.nan

    if n >= 3 and global_efficiency > 0:
        scores = np.array([betweenness[node] for node in nodes])

        most_central = np.flatnonzero(
            np.isclose(scores, scores.max())
        )

        efficiencies_after_removal = []

        for i in most_central:
            keep = np.arange(n) != i
            A_removed = A[np.ix_(keep, keep)]

            D_removed = shortest_path(
                A_removed, method="FW",
                directed=False, unweighted=True
            )

            # Keep original denominator after node removal
            new_efficiency = efficiency_from_distances(D_removed, n)
            efficiencies_after_removal.append(new_efficiency)

        mean_removed = np.mean(efficiencies_after_removal)
        fragility = max(
            0.0, (global_efficiency - mean_removed) / global_efficiency
        )

    return avg_path, diameter, lcc_fraction, global_efficiency, fragility

# helper function for volatility
def get_edge_set(edges):
    return frozenset(
        (e["source"], e["target"], e.get("type"), e.get("relation"))
        for e in edges
    )

#Volatility, Jaccard distance between consecutive network edge sets
def calc_volatility(current_edges, previous_edges):
    if previous_edges is None:
        return np.nan

    intersection = len(current_edges & previous_edges)
    union = len(current_edges | previous_edges)

    return 1.0 - intersection / union if union else 0.0
