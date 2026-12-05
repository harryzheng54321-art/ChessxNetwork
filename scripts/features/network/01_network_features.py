from pathlib import Path
from itertools import groupby
import pandas as pd
import pyarrow.parquet as pq

from topology import (build_G, get_active_G, calc_influence_metrics,
                      calc_structural_metrics, get_edge_set, calc_volatility,
                      player_influence_metrics)

from centrality import centrality_scores, game_centrality, summarise_centrality

from interactions import interaction_metrics, player_interactions

INPUT = Path('data/processed/0_graph_data.parquet')
OUTPUT = Path('data/processed/network_features.csv')

# Temporal features
CENTRALITY_SHIFTS = ['max_betweenness_piece', 'max_betweenness_square', 'max_pagerank_piece', 'max_pagerank_square']
INTERACTION_SHIFTS = ['attack_defense_balance', 'cross_midline_ratio']

# ==========================================
# 1. POSITION FEATURE EXTRACTOIN
# ==========================================

def position_features(row, previous_edges, pre_move):

    nodes, edges = row['nodes'], row['edges']

    G = build_G(nodes, edges)

    active_G = get_active_G(G)
    bet, pr = centrality_scores(active_G) # centrality.py

    # topology.py
    density, influence_entropy = calc_influence_metrics(G)
    path, diameter, lcc, efficiency, fragility = calc_structural_metrics(active_G, bet)

    edge_set = get_edge_set(edges)

    # orgainse returned values into a dictionary
    topology = {
        'influence_density': density, 'influence_entropy': influence_entropy,
        'avg_path_length': path, 'diameter': diameter, 'lcc_fraction': lcc,
        'active_node_fraction': len(active_G)/len(G), 'global_efficiency': efficiency,
        'targeted_fragility': fragility,
        'network_volatility': calc_volatility(edge_set, previous_edges),
    }

    # ==========================================
    # Player-specific features
    lookup = {n['id']: n for n in nodes} # to retrieve attributes directly from identifier
    influence = [e for e in edges if e['type'] == 'influence'] # only 'influence' edges
    turn = row['fen'].split()[1] # to see who's turn it is 

    # Robustness
    if turn not in ('w', 'b'):
        raise ValueError(f'Invalid FEN side to move: {turn}')
    
    colour = 'white' if turn == 'w' else 'black'
    player = {}

    if pre_move: # calculated from immediately before player makes a move
        # To identify player's own pieces
        pieces = [n['id'] for n in nodes if n['node_type'] == 'piece' and n['colour'] == colour]
        piece_set = set(pieces)

        own = [e for e in influence if e['source'] in piece_set]

        player.update(player_influence_metrics(pieces, own))
        player.update(player_interactions(own, lookup))
        player.update(summarise_centrality(pieces, bet, pr, 'piece'))

    # Combining all POSITION features
    record = {'game_id': row['game_id'], 'ply': row['ply'], 'colour': colour,
              **topology, **game_centrality(active_G, bet, pr),
              **interaction_metrics(influence, lookup), 
              **{f'player__{k}': v for k, v in player.items()}}
    
    return record, edge_set

# ==========================================
# 2.GAME FEATURE EXTRACTION
# ==========================================

def G_rows():
    parquet = pq.ParquetFile(INPUT)

    for batch in parquet.iter_batches(batch_size=256, columns=['game_id', 'ply', 'fen', 'nodes', 'edges']):
        yield from batch.to_pylist()


def add_shifts(df):
    # i.e. include temporal aspect throughout game
    columns = list(df.columns)

    for name in CENTRALITY_SHIFTS + INTERACTION_SHIFTS:
        shift = df.groupby('game_id')[name].diff()

        df[f'shift_{name}'] = shift
        df[f'abs_shift_{name}'] = shift.abs()
        # For game features, calculates shift between different consecutive positions

    # interactions.py
    idx = columns.index('attack_defense_balance')
    player_columns = [i for i, c in enumerate(columns) if c.startswith('player__')]

    if not player_columns:
        raise ValueError('No pre-move positions found')
    
    player_idx = player_columns[0]
    shift_cols = lambda names: [c for n in names for c in (f'shift_{n}', f'abs_shift_{n}')]

    return df[columns[:idx] + shift_cols(CENTRALITY_SHIFTS)
              + columns[idx:player_idx] + shift_cols(INTERACTION_SHIFTS) + columns[player_idx:]]

# ==========================================
# 3. FINAL PROCESSING
# ==========================================

def main():
    records = []
    for expected_id, (gid, rows) in enumerate(groupby(G_rows(), key=lambda r: r['game_id'])):

        if gid != expected_id:
            raise ValueError('Graph games must be stored in sequential game_id order')
        
        game = list(rows)
        previous = None

        for ply, row in enumerate(game):

            if row['ply'] != ply:
                raise ValueError(f'Non-consecutive plies in game {gid}')
            
            record, previous = position_features(row, previous, pre_move=ply < len(game)-1)
            records.append(record)

            if len(records) % 1000 == 0:
                print(f'Processed {len(records):,} positions', flush=True)

    if not records:
        raise ValueError('No graph positions')
    
    df = add_shifts(pd.DataFrame(records))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f'Saved {len(df):,} positions to {OUTPUT}')


if __name__ == '__main__':
    main()
