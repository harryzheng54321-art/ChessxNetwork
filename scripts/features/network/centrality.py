import networkx as nx
import numpy as np

# Betweenness centrality and PageRank

def centrality_scores(active_G):
    # Calculates betweenness centrality and PageRank for full active graph (connected, unweighted, undirected)
    return (nx.betweenness_centrality(active_G, normalized=True, weight=None), # normalised
            nx.pagerank(active_G, alpha=.85, weight=None))


def summarise_centrality(nodes, betweenness, pagerank, node_type):
    # max and std for given node types
    metrics = {}

    for name, values in [('betweenness', betweenness), ('pagerank', pagerank)]:

        scores = np.array([values[node] for node in nodes], dtype=float)

        metrics[f'max_{name}_{node_type}'] = scores.max() if len(scores) else np.nan
        metrics[f'std_{name}_{node_type}'] = scores.std() if len(scores) else np.nan
    return metrics

# wrapper function
def game_centrality(active_G, betweenness, pagerank):

    metrics = {}
    #separates piece/square node types, runs through summarise_centrality
    for node_type in ['piece', 'square']:
        nodes = [n for n, d in active_G.nodes(data=True) if d['node_type'] == node_type]
        metrics.update(summarise_centrality(nodes, betweenness, pagerank, node_type))
    return metrics
