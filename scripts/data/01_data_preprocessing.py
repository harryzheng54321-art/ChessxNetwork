import chess
import chess.pgn
import pandas as pd
from typing import Dict, List, Any
import os

PGN_FILE_PATH = "data/raw/2016-17_classical.pgn"       
OUTPUT_FILE_PATH = "data/processed/0_graph_data.parquet" 
MAX_GAMES = None

# ==========================================
# 1. SINGLE-PIECE
# ==========================================
def piece_influence(board, square):
    piece = board.piece_at(square)

    if piece is None:
        return set()

    attacked = set()

    #for knight/pawn/king, basic operation of influence = attacked squares
    if piece.piece_type not in (chess.ROOK, chess.BISHOP, chess.QUEEN):
        return board.attacks(square)


    #for rook+queen; bishop+queen battery -so can bypass piece of same colour and continued influence
    directions = []

    if piece.piece_type in (chess.ROOK, chess.QUEEN):
        directions += [(1, 0), (-1, 0), (0, 1), (0, -1)]

    if piece.piece_type in (chess.BISHOP, chess.QUEEN):
        directions += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    #sets up vectors for potential influence

    file = chess.square_file(square)
    rank = chess.square_rank(square)

    for df, dr in directions:

        f = file + df
        r = rank + dr

        while 0 <= f < 8 and 0 <= r < 8:
        #keeps influence w/in bounds of board

            sq = chess.square(f, r) #sets up coordinates of board
            occupant = board.piece_at(sq)

            if occupant is None:
                attacked.add(sq)
                #goes through each potential vector translation (for bishop/queen or rook/queen), and adds attacked_nodes

            else:
                if occupant.color != piece.color:
                    attacked.add(sq)
                    break
                #where square is different colour - no more nodes added after it

                if occupant.color == piece.color:
                    pt = occupant.piece_type

                    is_rook_ray = (df == 0 or dr == 0)
                    is_bishop_ray = (abs(df) == abs(dr))

                    can_participate = (
                        (pt == chess.QUEEN) or
                        (pt == chess.ROOK and is_rook_ray) or
                        (pt == chess.BISHOP and is_bishop_ray)
                    )
                    #sets queen, rook and bishop into special cases (w/ queen in both diagonal and long/lat batteries, whereas rook/bishop only in respective ones)

                    attacked.add(sq)
                    #so will add a node with the attacked square (i.e. queen on d1 has an edge with e.g. knight on d5)

                    if pt == chess.PAWN and is_bishop_ray:
                    #special case - if e.g. Bg2, pawn d5 - will have edge from B_g2 to c6, but no further

                        if (
                            (occupant.color == chess.WHITE and dr == 1) or
                            (occupant.color == chess.BLACK and dr == -1)
                            #this time has a direction, as if Black Bishop/Pawn, will only have influence from vector of dr = -1 i.e. down the board
                        ):

                            nf = f + df
                            nr = r + dr
                            #rather than through a while loop (as is only a short-distance one-off 'battery')

                            if 0 <= nf < 8 and 0 <= nr < 8:
                                attacked.add(chess.square(nf, nr))
                        break  

                    if can_participate:
                        #so bypass if same colour, and vector translation/adding edges continues through battery
                        pass
                    else:
                        #if e.g. different colour or queen + knight, then breaks
                        break

            f += df
            r += dr
            #moves through vector translations in a while loop

    return attacked


# ==========================================
# 2. NETWORK BUILDER
# ==========================================
def influence(board: chess.Board) -> Dict[str, List[Any]]:

    nodes = []
    edges = []

    def get_piece_id(piece, sq):
        colour = 'w' if piece.color == chess.WHITE else 'b'
        return f"{colour}{piece.symbol().upper()}_{chess.square_name(sq)}"

    def get_square_id(sq):
        return f"s_{chess.square_name(sq)}"

    # Create nodes for all 64 squares
    for sq in chess.SQUARES:
        nodes.append({
            "id": get_square_id(sq),
            "node_type": "square",
            "square": chess.square_name(sq),
            "rank": chess.square_rank(sq),
            "file": chess.square_file(sq)
        })

    for sq in chess.SQUARES:
        piece = board.piece_at(sq)

        if piece is None:
            continue

        square_id = get_square_id(sq)
        piece_id = get_piece_id(piece, sq)

        # Creates piece node (w/ attributes)
        nodes.append({
            "id": piece_id,
            "node_type": "piece",
            "colour": "white" if piece.color == chess.WHITE else "black",
            "piece_type": chess.piece_name(piece.piece_type),
            "square": chess.square_name(sq),
            "rank": chess.square_rank(sq),
            "file": chess.square_file(sq)
        })

        # Edge w/ square occupied by piece
        edges.append({
            "source": square_id, # (directed graph)
            "target": piece_id,
            "type": "occupied_by",
            "weight": 1.0
        })

    # Piece -> Square edges
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)

        if piece is None:
            continue

        source_id = get_piece_id(piece, sq)
        influenced_squares = piece_influence(board, sq) #using influence function for 'influened' squares

        for target_sq in influenced_squares:
            square_id = get_square_id(target_sq)
            target_piece = board.piece_at(target_sq)

            # Edge attributes
            influence_edge = {
                "source": source_id,
                "target": square_id,
                "type": "influence",
                "weight": 1.0
            }

            # Special case: whether influence is an attack (square contains target piece of opposite colour) or defence (of same colour)
            if target_piece:
                influence_edge["relation"] = (
                    "attack"
                    if target_piece.color != piece.color 
                    else "defend"
                )
            else:
                influence_edge["relation"] = "empty_square" #otherwise 'empty_square' influence edge relation

            edges.append(influence_edge)

    return {"nodes": nodes, "edges": edges}

# ==========================================
# 3. MAIN PREPROCESSING LOOP
# ==========================================
def preprocess_pgn(pgn_path: str, output_path: str, max_games: int = None):
    #Processes data/raw/2016-17_classical.pgn into data/processed/0_graph_data.parquet

    if not os.path.exists(pgn_path):
        raise FileNotFoundError(f"PGN file not found at {pgn_path}")

    print(f"Starting preprocessing for {pgn_path}...")
    
    records = []
    game_id = 0
    
    with open(pgn_path, 'r', encoding='utf-8', errors='ignore') as pgn_file:
        while True:
            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break
                
            if max_games is not None and game_id >= max_games:
                break

            # Reads one game at a time    
            result = game.headers.get("Result", "*")
            board = game.board()

            moves = [None, *game.mainline_moves()]
            # None is starting position

            for ply, move in enumerate(moves): #where ply is one move per player (i.e. 1 full move = 2 plies)
                if move is not None:
                    board.push(move)

                network_feats = influence(board)

                records.append({
                    "game_id": game_id,
                    "ply": ply,
                    "fen": board.fen(),
                    "game_result": result,
                    "nodes": network_feats["nodes"],
                    "edges": network_feats["edges"]
                })
                
            game_id += 1
            if game_id % 50 == 0:
                print(f"Processed {game_id} games... ({len(records)} total states)")
                # Tracker

    print(f"Finished parsing. Total states: {len(records)}")
    
    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_parquet(output_path, engine='pyarrow', index=False)
    print(f"Successfully saved to {output_path}")

# Mini validation Test (mainly in scripts/data/02_data_inspection.py)
if __name__ == "__main__":
    test_network = influence(chess.Board())

    assert len(test_network["nodes"]) == 96
    # 96 nodes in total (32 pieces + 64 squares)

    assert sum(
        node["node_type"] == "piece"
        for node in test_network["nodes"]
    ) == 32

    assert sum(
        node["node_type"] == "square"
        for node in test_network["nodes"]
    ) == 64

    assert sum(
        edge["type"] == "occupied_by"
        for edge in test_network["edges"]
    ) == 32

    print("Graph construction test passed.")
    preprocess_pgn(PGN_FILE_PATH, OUTPUT_FILE_PATH, MAX_GAMES)
