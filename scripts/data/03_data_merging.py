from pathlib import Path
import chess.pgn
import numpy as np
import pandas as pd

DATA = Path('data/processed')
PGN = Path('data/raw/2016-17_classical.pgn')

EVENTS = ['m_dev', 'Q_dev_move', 'C_move_num']

SIDE_FEATURES = EVENTS + ['Q_life_moves', 'M_chg', 'Mob_avg',
                         'P_chg', 'P_ctrl', 'C_ctrl', 'S_adv']

PLAYER_NETWORK = ['influence_density', 'influence_entropy', 'attack_edges',
                  'defense_edges', 'attack_defense_balance', 'cross_midline_ratio',
                  'shared_influence_fraction', 'max_betweenness_piece',
                  'std_betweenness_piece', 'max_pagerank_piece', 'std_pagerank_piece']

GAME_NETWORK = [
    'influence_density', 'influence_entropy', 'avg_path_length', 'diameter',
    'lcc_fraction', 'active_node_fraction', 'global_efficiency',
    'targeted_fragility', 'network_volatility',
    'max_betweenness_piece', 'std_betweenness_piece', 'max_pagerank_piece',
    'std_pagerank_piece', 'max_betweenness_square', 'std_betweenness_square',
    'max_pagerank_square', 'std_pagerank_square',
    'shift_max_betweenness_piece', 'abs_shift_max_betweenness_piece',
    'shift_max_betweenness_square', 'abs_shift_max_betweenness_square',
    'shift_max_pagerank_piece', 'abs_shift_max_pagerank_piece',
    'shift_max_pagerank_square', 'abs_shift_max_pagerank_square',
    'attack_defense_balance', 'attack_edges', 'defense_edges',
    'cross_midline_edges', 'cross_midline_ratio',
    'shift_attack_defense_balance', 'abs_shift_attack_defense_balance',
    'shift_cross_midline_ratio', 'abs_shift_cross_midline_ratio',
]


# ==========================================
# 1. CONVENTIONAL FEATURES AND METADATA
# ==========================================

# Helper function: merge datasets without losing or duplicating observations
def merge_exact(left, right, on):

    merged = left.merge(right, on=on, how='outer',
                        validate='one_to_one', indicator=True)

    if not merged['_merge'].eq('both').all():
        raise ValueError(f'Unmatched observations on {on}')

    return merged.drop(columns='_merge')


def load_game_features():

    games = pd.read_csv(DATA / 'game_structure.csv')

    # Combine the three conventional feature datasets by game ID
    for filename in ['material_dynamics.csv', 'positional.csv']:

        features = pd.read_csv(DATA / filename)
        games = merge_exact(
            games, features.drop(columns='result', errors='ignore'),
            on='game_id'
        )

    return games.sort_values('game_id').reset_index(drop=True)


# Extract player identities, tournament information and game metadata from PGN
def read_metadata():

    records = []

    with PGN.open(encoding='utf-8-sig') as f:

        while (game := chess.pgn.read_game(f)) is not None:

            if game.errors:
                raise ValueError(f'PGN parsing error in game {len(records)}')

            h = game.headers

            # Use game date if event year is unavailable
            year = (h.get('EventDate', '?') if h.get('EventDate', '?')[:4].isdigit()
                    else h.get('Date', '?'))[:4]

            records.append({
                'game_id': len(records),
                'white': h.get('White', '?').strip(),
                'black': h.get('Black', '?').strip(),

                # Tournament identifier for grouped classification
                'tournament': ' | '.join([h.get('Event', '?'), h.get('Site', '?'), year]),

                'pgn_result': h.get('Result', '*'),
                'total_plies': sum(1 for _ in game.mainline_moves()),
                'first_colour': 'white' if game.board().turn else 'black',
            })

    return pd.DataFrame(records)


# ==========================================
# 2. NETWORK FEATURE VALIDATION
# ==========================================

def load_network(games):

    states = pd.read_csv(DATA / 'network_features.csv')
    required = ['game_id', 'ply', 'colour'] + GAME_NETWORK + [
        f'player__{f}' for f in PLAYER_NETWORK
    ]

    # Validate feature columns and sort positions chronologically
    if set(states.columns) != set(required):
        raise ValueError('Unexpected network feature schema; rerun 01_network_features.py')

    states = states[required].sort_values(['game_id', 'ply']).reset_index(drop=True)

    # Duplicate positions and inconsistent game IDs
    if states.duplicated(['game_id', 'ply']).any():
        raise ValueError('Duplicate graph positions')

    if set(states.game_id) != set(games.game_id):
        raise ValueError('Graph and PGN game IDs differ')

    # Each game contains one position per ply, plus the initial position
    counts = states.groupby('game_id').size().reindex(games.game_id)

    if not np.array_equal(counts.to_numpy(), games.total_plies.to_numpy() + 1):
        raise ValueError('Graph counts disagree with PGN move counts')

    if not states.ply.eq(states.groupby('game_id').cumcount()).all():
        raise ValueError('Non-consecutive plies')

    # Validate alternating sides to move against the initial PGN position
    first = states.game_id.map(games.set_index('game_id').first_colour)

    expected = np.where(states.ply % 2 == 0, first,
                        np.where(first == 'white', 'black', 'white'))

    if not states.color.eq(expected).all():
        raise ValueError('Graph and PGN sides to move disagree')

    return states


# ==========================================
# 3. GAME-LEVEL NETWORK AGGREGATION
# ==========================================

def aggregate_game_network(states):

    rules = {}

    for col in GAME_NETWORK:

        # Signed shifts (net directional change and variability)
        if col.startswith('shift_'):
            rules[col] = ['mean', 'std']

        # Absolute shifts, peak centrality and edge counts for typical and extreme values
        elif col.startswith(('abs_shift_', 'max_')) or col in [
            'attack_edges', 'defense_edges', 'cross_midline_edges'
        ]:
            rules[col] = ['mean', 'max']

        # Volatility - typical change, variability and maximum change
        elif col == 'network_volatility':
            rules[col] = ['mean', 'std', 'max']

        # Other metrics incl. typical positional characteristics and variability
        else:
            rules[col] = ['mean', 'std']

    # Aggregate all positions within each game, including the final position
    summary = states.groupby('game_id').agg(rules)
    summary.columns = [f'net__{f}_{stat}' for f, stat in summary.columns]

    if len(summary.columns) != 69:
        raise ValueError('Expected 69 game network features')

    return summary.reset_index()


# ==========================================
# 5. PLAYER-LEVEL DATASET
# ==========================================

def build_player_dataset(games, states):

    # Exclude games with missing player identities from player analysis only
    missing = games[['white', 'black']].fillna('').isin(['?', '']).any(axis=1)

    if missing.any():
        games.loc[missing, ['game_id', 'white', 'black', 'tournament']].to_csv(
            DATA / 'excluded_games.csv', index=False
        )

    print(f'Excluded {missing.sum()} games from player analysis due to missing identities')

    valid = games.loc[~missing].copy().replace([np.inf, -np.inf], np.nan)

    if valid.empty or valid.white.eq(valid.black).any():
        raise ValueError('No valid player games or unexpected self-match; check PGN names')

    # Event encoding w/ occurrence indicator (1 if event occurs, 0 otherwise)
    # non-occurring events assigned a move number beyond the end of the game
    for event in EVENTS:

        for side in ['w', 'b']:
            col = f'{event}_{side}'
            valid[f'{col}_occurred'] = valid[col].notna().astype(int)
            valid[col] = valid[col].fillna(np.ceil(valid.n_moves) + 1)

    # Separate White and Black features into individual player-game observations
    rows = []

    for side, colour, opponent in [('w', 'white', 'black'), ('b', 'black', 'white')]:

        frame = valid[['game_id', 'tournament']].copy()
        frame['player'] = valid[colour]
        frame['opponent'] = valid[opponent]
        frame['colour'] = colour

        # Conventional player-specific features
        for feature in SIDE_FEATURES:
            frame[f'game__{feature}'] = valid[f'{feature}_{side}']

        # Additional event occurrence indicators
        for event in EVENTS:
            frame[f'game__{event}_occurred'] = valid[f'{event}_{side}_occurred']

        rows.append(frame)

    # Two player observations per game
    players = pd.concat(rows, ignore_index=True)

    # Exclude final positions
    lengths = valid.set_index('game_id').total_plies

    pre_move = states[
        states.game_id.isin(lengths.index)
        & (states.ply < states.game_id.map(lengths))
    ]

    cols = [f'player__{f}' for f in PLAYER_NETWORK]

    # Aggregate player network features across their own pre-move positions
    summary = pre_move.groupby(['game_id', 'colour'])[cols].agg(['mean', 'std'])

    summary.columns = [
        f'net__{f.removeprefix("player__")}_{stat}'
        for f, stat in summary.columns
    ]

    summary = summary.reset_index()

    # Combine conventional and network player features
    players = players.merge(
        summary, on=['game_id', 'colour'], how='left',
        validate='one_to_one', indicator=True
    )

    # Robustness
    if not players['_merge'].eq('both').all() or len(players) != 2 * len(valid):
        raise ValueError('Missing player-side network features')

    return players.drop(columns='_merge')


# ==========================================
# 4. MAIN PROCESSING
# ==========================================

def main():

    conventional = load_game_features()

    # Merge conventional features with PGN metadata
    games = merge_exact(
        conventional, read_metadata(), on='game_id'
    ).sort_values('game_id')

    # Validate game lengths and results against original PGN
    if (not np.allclose(games.n_moves * 2, games.total_plies)
            or not games.result.eq(games.pgn_result).all()):
        raise ValueError('PGN move counts or results differ from conventional features')

    states = load_network(games)

    # Game-level dataset: one observation per game
    master = merge_exact(
        conventional, aggregate_game_network(states), on='game_id'
    )

    # Player-level dataset: one observation per player per game
    players = build_player_dataset(games, states)

    master.to_csv(DATA / 'master_dataset.csv', index=False)
    players.to_csv(DATA / 'player_dataset.csv', index=False)

    print(f'Master dataset: {master.shape}; player dataset: {players.shape}')
    print('Saved both datasets in', DATA)


if __name__ == '__main__':
    main()