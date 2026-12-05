import chess
import chess.pgn
import pyarrow.parquet as pq
from collections import Counter
from itertools import zip_longest

INPUT_FILE = "data/processed/0_graph_data.parquet"
PGN_FILE = "data/raw/2016-17_classical.pgn"
MAX_GAMES = None
BATCH_SIZE = 512

# ==========================================
# 1. READ PGN AND PARQUET FILES
# ==========================================

def expected_positions():
    # loads positions from PGN file
    with open(PGN_FILE, encoding="utf-8", errors="ignore") as f:

        game_id = 0

        while MAX_GAMES is None or game_id < MAX_GAMES:
            game = chess.pgn.read_game(f)

            if game is None:
                break

            if game.errors:
                raise ValueError(f"PGN parsing errors in game {game_id}")

            #generator function
            board = game.board()
            result = game.headers.get("Result", "*")
            yield game_id, 0, result, board

            for ply, move in enumerate(game.mainline_moves(), start=1):
                board.push(move)
                yield game_id, ply, result, board

            game_id += 1


def parquet_rows():
    # loads rows from Parquet file
    parquet = pq.ParquetFile(INPUT_FILE)
    for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
        yield from batch.to_pylist()

# reusable validation function
def require(condition, message):
    if not condition:
        raise ValueError(message)


# ==========================================
# 2. VALIDATION FUNCTION FOR EACH ROW
# ==========================================

def validate_graph(row, board):

    squares = {f"s_{chess.square_name(sq)}": sq for sq in chess.SQUARES}
    pieces = {}

    # piece attributes (colour, type, square)
    for sq, piece in board.piece_map().items():
        colour = "w" if piece.color == chess.WHITE else "b"
        piece_id = f"{colour}{piece.symbol().upper()}_{chess.square_name(sq)}"
        pieces[piece_id] = (sq, piece)

    nodes = row["nodes"]
    ids = [node["id"] for node in nodes]

    # Check for duplicates, whether matches with expected node set
    require(len(ids) == len(set(ids)), "Duplicate node IDs")
    require(set(ids) == set(squares) | set(pieces), "Nodes disagree with board")

    for node in nodes:
        node_id = node["id"]

        # Check square nodes
        if node_id in squares:
            sq = squares[node_id]
            require(node["node_type"] == "square", "Incorrect square node type")

        # Check piece nodes
        else:
            sq, piece = pieces[node_id]
            colour = "white" if piece.color == chess.WHITE else "black"

            require(node["node_type"] == "piece", "Incorrect piece node type")
            require(node["colour"] == colour, "Incorrect piece colour")
            require(node["piece_type"] == chess.piece_name(piece.piece_type), "Incorrect piece type")

        # Check all nodes
        require(node["square"] == chess.square_name(sq), "Incorrect square")
        require(node["rank"] == chess.square_rank(sq), "Incorrect rank")
        require(node["file"] == chess.square_file(sq), "Incorrect file")

    seen = set()
    occupation = set()
    influence = set()

    # Validating edge types
    for edge in row["edges"]:

        u, v = edge["source"], edge["target"]

        # Duplicates
        require((u, v) not in seen, "Duplicate directed edge")
        seen.add((u, v))

        # (for now, keeping graph basically unweighted)
        require(edge["weight"] == 1.0, "Incorrect edge weight")

        # 'occupied_by' starts w/ square ends w/ piece
        if edge["type"] == "occupied_by":
            require(u in squares and v in pieces, "Invalid occupation direction")
            require(squares[u] == pieces[v][0], "Incorrect occupation square")
            occupation.add((u, v))

        elif edge["type"] == "influence":
            require(u in pieces and v in squares, "Invalid influence direction") # directed edge (piece -> square)

            source_piece = pieces[u][1]
            target_piece = board.piece_at(squares[v])

            # 'defend' and 'attack' edge types
            relation = ("empty_square" if target_piece is None else
                        "defend" if source_piece.color == target_piece.color else "attack")
            
            require(edge["relation"] == relation, "Incorrect influence relation")

            influence.add((u, v))
        else:
            raise ValueError(f"Unknown edge type: {edge['type']}")

    expected_occupation = {
        (f"s_{chess.square_name(sq)}", piece_id)
        for piece_id, (sq, _) in pieces.items()
    }
    require(occupation == expected_occupation, "Missing occupation edges")

    # Influence edges (not full validation, but basic check)
    for piece_id, (sq, _) in pieces.items():

        for target in board.attacks(sq):
            require((piece_id, f"s_{chess.square_name(target)}") in influence, "Missing ordinary influence edge")
            # becuase normal board.attacks is subset of custom influence

    return len(nodes), len(influence)


# ==========================================
# 3. VALIDATE COMPLETE DATASET
# ==========================================

def main():
    print(f"Inspecting {INPUT_FILE}", flush=True)
    parquet = pq.ParquetFile(INPUT_FILE)
    print(f"Rows in Parquet: {parquet.metadata.num_rows:,}")

    states = Counter()
    results = Counter()
    total_nodes = total_influence = total_rows = 0

    for row, expected in zip_longest(parquet_rows(), expected_positions()):
        # pairs PGN position w/ parquet row
        require(row is not None and expected is not None, "Parquet and PGN have different numbers of positions")
        game_id, ply, result, board = expected

        try:
            # basic checks
            require(row["game_id"] == game_id, "Incorrect game ID or order")
            require(row["ply"] == ply, "Missing, duplicated or out-of-order ply")
            require(row["fen"] == board.fen(), "FEN disagrees with PGN")
            require(row["game_result"] == result, "Incorrect game result")
            require(board.is_valid(), "Invalid chess position")
            # runs previous function for each position
            n_nodes, n_influence = validate_graph(row, board)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Game {game_id}, ply {ply}: {exc}") from exc

        states[game_id] += 1

        # Count game results (once per game at ply 0)
        if ply == 0:
            results[result] += 1

        total_rows += 1
        total_nodes += n_nodes
        total_influence += n_influence

        # Tracker
        if total_rows % 5000 == 0:
            print(f"Validated {total_rows:,} positions", flush=True)

    require(total_rows > 0, "Dataset is empty")

    print("\nVALIDATION PASSED")
    print(f"Games: {len(states):,}")
    print(f"Board positions: {total_rows:,}")
    print(f"Average full-move equivalents: {(total_rows - len(states)) / (2 * len(states)):.2f}")
    print(f"Average nodes: {total_nodes / total_rows:.2f}")
    print(f"Average influence edges: {total_influence / total_rows:.2f}")
    print(f"Game results: {dict(results)}")


if __name__ == "__main__":
    main()
