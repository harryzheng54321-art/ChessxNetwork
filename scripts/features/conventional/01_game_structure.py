import chess
import chess.pgn
import pandas as pd
import os


PGN_FILE_PATH = "data/raw/2016-17_classical.pgn"
OUTPUT_FILE_PATH = "data/processed/game_structure.csv"
MAX_GAMES = None


# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================

# Opening (both kings have moved and rooks connected or > 40 plies)
def is_opening_over(board, king_moved) -> bool:

    # e.g. Castled
    if not all(king_moved.values()):
        return False

    def rooks_connected(color):

        rank = 0 if color == chess.WHITE else 7 # 1st or 8th rank
        rooks = list(board.pieces(chess.ROOK, color))

        files = sorted([
            chess.square_file(sq)
            for sq in rooks
            if chess.square_rank(sq) == rank
        ])

        # Must have at least 2 rooks on 1st/8th rank
        if len(files) < 2:
            return False

        # checks pieces between rooks
        for f in range(files[0] + 1, files[-1]):
            if board.piece_at(chess.square(f, rank)) is not None:
                return False

        return True
    return (rooks_connected(chess.WHITE) and rooks_connected(chess.BLACK))

# Endgame (no queens or total material < 26)
def is_endgame(board: chess.Board) -> bool:

    PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0} # king ignored for this

    if len(board.pieces(chess.QUEEN, chess.WHITE)) == 0 and len(board.pieces(chess.QUEEN, chess.BLACK)) == 0:
        return True

    total_material = sum(len(board.pieces(pt, c)) * val for pt, val in PIECE_VALUES.items() if pt != chess.KING for c in [chess.WHITE, chess.BLACK])
    return total_material < 26

# Converts ply to move number
def ply_to_move_number(ply):
    if ply is None: return None
    # White moves are even plies (0, 2, 4...), Black are odd (1, 3, 5...)
    # Move number is (ply / 2) rounded down + 1
    return (ply // 2) + 1

# ==========================================
# 2. FEATURE EXTRACTION
# ==========================================

WHITE_MINOR_SQUARES = [chess.B1, chess.G1, chess.C1, chess.F1]
BLACK_MINOR_SQUARES = [chess.B8, chess.G8, chess.C8, chess.F8]

def extract_structure_features(game: chess.pgn.Game) -> dict:
    board = game.board()
    total_plies = sum(1 for _ in game.mainline())
    total_moves = total_plies / 2

    # structural features
    white_all_dev_ply, black_all_dev_ply = None, None
    white_queen_first_move_ply, black_queen_first_move_ply = None, None
    white_queen_captured_ply, black_queen_captured_ply = None, None
    white_castled_ply, black_castled_ply = None, None
    white_castle_side, black_castle_side = None, None
    opening_plies, middlegame_plies, endgame_plies = 0, 0, 0

    # initialise tracking variables
    opening_ended, endgame_started = False, False
    ply = 0
    king_moved = {chess.WHITE: False, chess.BLACK: False}
    minor_unmoved = {chess.WHITE: set(WHITE_MINOR_SQUARES), chess.BLACK: set(BLACK_MINOR_SQUARES)}  
    white_minor_moved, black_minor_moved = set(), set() 
    queen_square = {chess.WHITE: chess.D1,chess.BLACK: chess.D8}

    for node in game.mainline():
        move = node.move
        colour = board.turn
        
        # Opening/Middlegame/Endgame phase detection (opening_plies, middlegame_plies, endgame_plies)
        if not opening_ended:
            if ply >= 40 or is_opening_over(board, king_moved):
                opening_ended = True
        if not endgame_started and is_endgame(board):
            endgame_started = True

        if endgame_started: endgame_plies += 1 # Count plies per phase
        elif opening_ended: middlegame_plies += 1
        else: opening_plies += 1

        # Track minor piece movement (for white_all_dev_ply and black_all_dev_ply)
        minor_unmoved[not colour].discard(move.to_square)

        if move.from_square in minor_unmoved[colour]:
            minor_unmoved[colour].remove(move.from_square) # Removes minor piee that has moved from the set of unmoved minor pieces

            if colour == chess.WHITE:
                white_minor_moved.add(move.from_square)
                if len(white_minor_moved) == 4:
                    white_all_dev_ply = ply
                    # 4 = all minor pieces have moved

            else:
                black_minor_moved.add(move.from_square)
                if len(black_minor_moved) == 4:
                    black_all_dev_ply = ply
        
        # Queen capture (white_queen_captured_ply, black_queen_captured_ply)
        enemy = not colour

        if move.to_square == queen_square[enemy]:
            queen_square[enemy] = None

            if enemy == chess.WHITE:
                white_queen_captured_ply = ply
            else:
                black_queen_captured_ply = ply

        # Queen first move (white_queen_first_move_ply, black_queen_first_move_ply)
        if move.from_square == queen_square[colour]:

            queen_square[colour] = move.to_square

            if colour == chess.WHITE:
                if white_queen_first_move_ply is None:
                    white_queen_first_move_ply = ply
            else:
                if black_queen_first_move_ply is None:
                    black_queen_first_move_ply = ply
        
        # Castling (white_castled_ply, black_castled_ply, white_castle_side, black_castle_side)
        if board.is_castling(move):

            side = 'kingside' if (move.to_square == chess.G1 or move.to_square == chess.G8) else 'queenside'

            if colour == chess.WHITE and white_castled_ply is None:
                white_castled_ply, white_castle_side = ply, side
            elif colour == chess.BLACK and black_castled_ply is None:
                black_castled_ply, black_castle_side = ply, side

        if board.piece_type_at(move.from_square) == chess.KING:
            king_moved[colour] = True
        
        board.push(move)
        ply += 1

    
    # Adds final features to a dictionary
    features = {'n_moves': total_moves}

    # Phase durations (absolute n(moves))
    features['n_op'] = opening_plies / 2
    features['n_mid'] = middlegame_plies / 2
    features['n_end'] = endgame_plies / 2

    # Minor-piece development move number
    features['m_dev_w'] = ply_to_move_number(white_all_dev_ply)
    features['m_dev_b'] = ply_to_move_number(black_all_dev_ply)

    # Queen first move number
    features['Q_dev_move_w'] = ply_to_move_number(white_queen_first_move_ply)
    features['Q_dev_move_b'] = ply_to_move_number(black_queen_first_move_ply)

    # Queen life
    if white_queen_captured_ply is not None:
        features['Q_life_moves_w'] = (white_queen_captured_ply + 1) / 2
    else:
        features['Q_life_moves_w'] = total_moves # If not captured, life = total moves

    if black_queen_captured_ply is not None:
        features['Q_life_moves_b'] = (black_queen_captured_ply + 1) / 2
    else:
        features['Q_life_moves_b'] = total_moves

    # Castling move number
    features['C_move_num_w'] = ply_to_move_number(white_castled_ply)
    features['C_move_num_b'] = ply_to_move_number(black_castled_ply)

    # Castling symmetry (opposite sides = assymmetric, same side = symmetric, no castling = none)
    if white_castled_ply is not None and black_castled_ply is not None:
        features['C_type'] = (
            'symmetric' if white_castle_side == black_castle_side
            else 'asymmetric'
        )
    elif white_castled_ply is not None or black_castled_ply is not None:
        features['C_type'] = 'asymmetric'
    else:
        features['C_type'] = 'none'

    return features

# ==========================================
# 3. MAIN PROCESSING
# ==========================================

def process_pgn(pgn_path: str, output_path: str, max_games: int = None):
    if not os.path.exists(pgn_path): raise FileNotFoundError(f"PGN file not found at {pgn_path}")
    print(f"Extracting structure features from {pgn_path}...")
    
    records = []
    game_id = 0
    
    with open(pgn_path, 'r', encoding='utf-8', errors='ignore') as pgn_file:
        while True:
            game = chess.pgn.read_game(pgn_file)
            if game is None: break
            if max_games is not None and game_id >= max_games: break
            
            features = extract_structure_features(game)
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