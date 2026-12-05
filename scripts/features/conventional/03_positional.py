import chess
import chess.pgn
import pandas as pd
import numpy as np
import os

PGN_FILE_PATH = "data/raw/2016-17_classical.pgn"
OUTPUT_FILE_PATH = "data/processed/positional.csv"
MAX_GAMES = None

CENTRAL_SQUARES = [chess.D4, chess.E4, chess.D5, chess.E5]

# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================

# Total number of pieces for a given colour (for e.g. mobility per piece calculations)
def count_pieces(board: chess.Board, colour: int) -> int:
    return sum(len(board.pieces(pt, colour)) for pt in chess.PIECE_TYPES)

# white_pawn_control_list, black_pawn_control_list
def squares_controlled_by_pawns(board: chess.Board, colour: int) -> int:
    controlled = set()
    for sq in board.pieces(chess.PAWN, colour):
        controlled.update(board.attacks(sq))
    return len(controlled)

# white_central_control_list, black_central_control_list
def central_control(board: chess.Board, colour: int) -> int:
    control = 0
    for sq in CENTRAL_SQUARES:
        piece = board.piece_at(sq)
        if piece and piece.color == colour: control += 1 # for pieces in centre
        elif board.attackers(colour, sq): control += 1
    return control

# white_opponent_half_list, black_opponent_half_list
def opponent_half_control(board: chess.Board, colour: int) -> int:
    controlled = 0
    opponent_squares = [sq for sq in chess.SQUARES if chess.square_rank(sq) >= 4] if colour == chess.WHITE else [sq for sq in chess.SQUARES if chess.square_rank(sq) <= 3]
    
    for sq in opponent_squares:
        piece = board.piece_at(sq)
        if piece and piece.color == colour: controlled += 1 # for pieces in opponent half
        elif board.attackers(colour, sq): controlled += 1
    return controlled

# ==========================================
# 2. FEATURE EXTRACTION
# ==========================================

def extract_positional_features(game: chess.pgn.Game) -> dict:
    board = game.board()

    # Initialise feature lists
    white_mobility_per_piece, black_mobility_per_piece = [], []
    white_pawn_control_list, black_pawn_control_list = [], []
    white_central_control_list, black_central_control_list = [], []
    white_opponent_half_list, black_opponent_half_list = [], []

    # Pawn move as proportion of total moves (P_chg_w, P_chg_b)
    white_pawn_moves, black_pawn_moves = 0, 0
    white_total_moves, black_total_moves = 0, 0
    
    for node in game.mainline():
        move = node.move
        colour = board.turn
        
        # pawn moves/total moves
        piece = board.piece_at(move.from_square)
        if piece and piece.piece_type == chess.PAWN:
            if colour == chess.WHITE: white_pawn_moves += 1
            else: black_pawn_moves += 1
        
        # for mobility per piece
        white_pieces = count_pieces(board, chess.WHITE)
        black_pieces = count_pieces(board, chess.BLACK)
        legal_moves = list(board.legal_moves)

        # features for each ply
        if colour == chess.WHITE:
            if white_pieces > 0: white_mobility_per_piece.append(len(legal_moves) / white_pieces) # mobility (legal moves) per piece
            white_pawn_control_list.append(squares_controlled_by_pawns(board, chess.WHITE))
            white_central_control_list.append(central_control(board, chess.WHITE))
            white_opponent_half_list.append(opponent_half_control(board, chess.WHITE))
            white_total_moves +=1 # for P_chg_w, P_chg_b calculation
        else:
            if black_pieces > 0: black_mobility_per_piece.append(len(legal_moves) / black_pieces)
            black_pawn_control_list.append(squares_controlled_by_pawns(board, chess.BLACK))
            black_central_control_list.append(central_control(board, chess.BLACK))
            black_opponent_half_list.append(opponent_half_control(board, chess.BLACK))
            black_total_moves +=1
        
        board.push(move)
    
    return {
        'Mob_avg_w': float(np.mean(white_mobility_per_piece)) if white_mobility_per_piece else 0.0,
        'Mob_avg_b': float(np.mean(black_mobility_per_piece)) if black_mobility_per_piece else 0.0,
        'P_chg_w': white_pawn_moves / white_total_moves if white_total_moves > 0 else 0.0,
        'P_chg_b': black_pawn_moves / black_total_moves if black_total_moves > 0 else 0.0,
        'P_ctrl_w': float(np.mean(white_pawn_control_list)) if white_pawn_control_list else 0.0,
        'P_ctrl_b': float(np.mean(black_pawn_control_list)) if black_pawn_control_list else 0.0,
        'C_ctrl_w': float(np.mean(white_central_control_list)) if white_central_control_list else 0.0,
        'C_ctrl_b': float(np.mean(black_central_control_list)) if black_central_control_list else 0.0,
        'S_adv_w': float(np.mean(white_opponent_half_list)) if white_opponent_half_list else 0.0,
        'S_adv_b': float(np.mean(black_opponent_half_list)) if black_opponent_half_list else 0.0
    }

# ==========================================
# 3. MAIN PROCESSING
# ==========================================

def process_pgn(pgn_path: str, output_path: str, max_games: int = None):
    if not os.path.exists(pgn_path): raise FileNotFoundError(f"PGN file not found at {pgn_path}")
    print(f"Extracting positional features from {pgn_path}...")
    
    records = []
    game_id = 0
    
    with open(pgn_path, 'r', encoding='utf-8', errors='ignore') as pgn_file:
        while True:
            game = chess.pgn.read_game(pgn_file)
            if game is None: break
            if max_games is not None and game_id >= max_games: break
            
            features = extract_positional_features(game)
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