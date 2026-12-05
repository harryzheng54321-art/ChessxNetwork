from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

DATA = Path('data/processed')
OUTPUT = Path('output')
RESULTS = OUTPUT / 'results'
SUPPORTING = OUTPUT / 'supporting'
PLAYER_DATA = DATA / 'player_dataset.csv'

SEED = 42
MIN_GAMES = 40 # min_games of a player to be considered for player profiling

EVENTS = ['m_dev', 'Q_dev_move', 'C_move_num'] # where event might not occur
SIDE_FEATURES = EVENTS + ['Q_life_moves', 'M_chg', 'Mob_avg',
                           'P_chg', 'P_ctrl', 'C_ctrl', 'S_adv'] # i.e. features that are calculated separately for w/n


# to separate main/supporting results
def analysis_dirs(stage):

    results = RESULTS / stage
    supporting = SUPPORTING / stage

    results.mkdir(parents=True, exist_ok=True)
    supporting.mkdir(parents=True, exist_ok=True)

    return results, supporting

# Loading dataset
def load_games():

    df = pd.read_csv(DATA / 'master_dataset.csv')

    # validation
    if df.game_id.duplicated().any():
        raise ValueError('Duplicate game IDs')
    
    df = df.replace([np.inf, -np.inf], np.nan)

    # Encodes missing events
    for event in EVENTS:

        for side in ['w', 'b']:

            col = f'{event}_{side}'

            df[f'{col}_occurred'] = df[col].notna().astype(int)
            df[col] = df[col].fillna(np.ceil(df.n_moves) + 1) # Represents move number beyond end of a game if event doesn't happen

    return df


def game_features(df):

    # Whitelists conventional features to ignore game_id/results for models
    conventional = ['n_moves', 'n_op', 'n_mid', 'n_end', 'M_std']
    conventional += [f'{f}_{s}' for f in SIDE_FEATURES for s in ['w', 'b']]
    conventional += [f'{f}_{s}_occurred' for f in EVENTS for s in ['w', 'b']]

    # Encoding castling type under symmetric/asymmetric (binary)
    game = df[conventional].copy()

    for category in ['symmetric', 'asymmetric']:
        game[f'C_type_{category}'] = (df.C_type == category).astype(float)
        # don't need third indicator because first two therefore contain no castling informaton

    network = df.filter(regex=r'^net__').select_dtypes(include='number')

    # Validation
    if len(network.columns) != 69:
        raise ValueError('Expected 69 game network features; rerun data merging')
    
    return {'game': game, 'network': network, 'combined': game.join(network)}
    # so separates game (conventional), network, and both features for models

# Key preprocessing function
def preprocess():
    return make_pipeline(SimpleImputer(strategy='median'), VarianceThreshold(), StandardScaler())
    # Any remaining missing values replaced w/ median; removes constant features (where features have identical values across games)
    # Standardises all to one scale

def load_players():
    # Loads preloaded player_dataset.csv only
    players = pd.read_csv(PLAYER_DATA).replace([np.inf, -np.inf], np.nan)
    metadata = {'game_id', 'player', 'opponent', 'colour', 'tournament'}

    required = metadata.copy()

    required |= {f'game__{f}' for f in SIDE_FEATURES}
    required |= {f'game__{f}_occurred' for f in EVENTS}
    # Adds elements to required columns

    # Validation checks
    if not required.issubset(players.columns):
        raise ValueError(f'Missing player columns: {required - set(players.columns)}')
    
    if len(players.filter(regex=r'^net__').columns) != 22: # Network colums checked separately
        raise ValueError('Expected 22 player network features; rerun data merging')
    
    if players.empty or players.duplicated(['game_id', 'colour']).any():
        raise ValueError('Empty dataset or duplicate player-game rows')
    
    if players[list(metadata)].isna().any().any():
        raise ValueError('Missing player metadata')
    
    for col in ['player', 'opponent']:

        if players[col].str.strip().isin(['?', '']).any():

            raise ValueError('Missing player names: clean the PGN and rerun merging')
        
    if not players.groupby('game_id').colour.agg(set).map(lambda s: s == {'white', 'black'}).all():
        raise ValueError('Expected one row per colour in each game')
    
    w = players[players.colour.eq('white')].set_index('game_id').sort_index()
    b = players[players.colour.eq('black')].set_index('game_id').sort_index()

    if (players.player.eq(players.opponent).any() or not
            (w.player.eq(b.opponent).all() and b.player.eq(w.opponent).all()
             and w.tournament.eq(b.tournament).all())):
        
        raise ValueError('Inconsistent player identities or tournament metadata')
    
    return players
