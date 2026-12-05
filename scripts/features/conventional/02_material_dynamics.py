import chess
import chess.pgn
import pandas as pd
import numpy as np
import os


PGN_FILE_PATH = "data/raw/2016-17_classical.pgn"
OUTPUT_FILE_PATH = "data/processed/material_dynamics.csv"
MAX_GAMES = None

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================

# White and black material total value captured
def calculate_material(board: chess.Board, colour: int) -> int:
    return sum(len(board.pieces(pt, colour)) * val for pt, val in PIECE_VALUES.items())

# Standard deviation of material balance over the course of the game
def get_material_balance(board: chess.Board) -> int:
    return calculate_material(board, chess.WHITE) - calculate_material(board, chess.BLACK)

# ==========================================
# 2. FEATURE EXTRACTION
# ==========================================

def extract_material_features(game: chess.pgn.Game) -> dict:
    board = game.board()

    # Initialise feature counters
    white_material_captured = 0
    black_material_captured = 0
    material_balances = []
    
    for node in game.mainline():
        move = node.move
        colour = board.turn
        
        # Track material balance
        material_balances.append(get_material_balance(board))
        
        # Track captures value
        if board.is_capture(move):

            # incl. en passant special case
            if board.is_en_passant(move):
                captured_value = PIECE_VALUES[chess.PAWN]

            else:
                captured_piece = board.piece_at(move.to_square)
                captured_value = (
                    PIECE_VALUES[captured_piece.piece_type]
                    if captured_piece else 0
                )

            if colour == chess.WHITE:
                white_material_captured += captured_value

            else:
                black_material_captured += captured_value
                
        board.push(move)
        
    # Final material balance at end of game
    material_balances.append(get_material_balance(board))
    
    return {
        'M_chg_w': white_material_captured,
        'M_chg_b': black_material_captured,
        'M_std': float(np.std(material_balances)) if material_balances else 0.0
    }

# ==========================================
# 3. MAIN PROCESSING
# ==========================================

def process_pgn(pgn_path: str, output_path: str, max_games: int = None):
    if not os.path.exists(pgn_path): raise FileNotFoundError(f"PGN file not found at {pgn_path}")
    print(f"Extracting material features from {pgn_path}...")
    
    records = []
    game_id = 0
    
    with open(pgn_path, 'r', encoding='utf-8', errors='ignore') as pgn_file:
        while True:
            game = chess.pgn.read_game(pgn_file)
            if game is None: break
            if max_games is not None and game_id >= max_games: break
            
            features = extract_material_features(game)
            features['game_id'] = game_id
            features['result'] = game.headers.get('Result', '*')
            records.append(features)
            
            game_id += 1
            if game_id % 50 == 0: print(f"Processed {game_id} games...")
    
    print(f"Finished. Total games: {len(records)}")
    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    process_pgn(PGN_FILE_PATH, OUTPUT_FILE_PATH, MAX_GAMES)