"""Independent verification of engine.py against python-chess (test oracle only).

1. Random positions: my legal move list must equal python-chess's, exactly.
2. Random positions: my perft counts must equal python-chess's perft counts.
3. Self-play: every move the engine picks must be legal, in real games.

python-chess is never used by the engine itself. It is only the referee here.
"""

import random
import sys
import time

import chess

import engine


def my_uci(pos, move):
    frm, to, promo = move
    text = engine.square_name(frm) + engine.square_name(to)
    if promo:
        text += "nbrq"[promo - 2]
    return text


def random_positions(count, seed=1):
    """Walk random legal games and yield (fen, board) along the way."""
    rng = random.Random(seed)
    seen = 0
    while seen < count:
        board = chess.Board()
        for _ in range(rng.randint(2, 90)):
            if board.is_game_over():
                break
            yield board.fen(), board
            seen += 1
            if seen >= count:
                break
            board.push(rng.choice(list(board.legal_moves)))


def check_move_lists(count):
    bad = 0
    for fen, board in random_positions(count):
        pos = engine.Position(fen)
        mine = sorted(my_uci(pos, m) for m in pos.legal_moves())
        theirs = sorted(m.uci() for m in board.legal_moves)
        if mine != theirs:
            bad += 1
            if bad <= 5:
                print("MISMATCH", fen)
                print("  extra  ", [m for m in mine if m not in theirs])
                print("  missing", [m for m in theirs if m not in mine])
    print("move lists: {} positions, {} mismatches".format(count, bad))
    return bad


def oracle_perft(board, depth):
    if depth == 0:
        return 1
    total = 0
    for move in board.legal_moves:
        board.push(move)
        total += oracle_perft(board, depth - 1)
        board.pop()
    return total


def check_perft(count, depth=3):
    bad = 0
    for fen, board in random_positions(count, seed=7):
        pos = engine.Position(fen)
        mine = engine.perft(pos, depth)
        theirs = oracle_perft(board, depth)
        if mine != theirs:
            bad += 1
            if bad <= 5:
                print("PERFT MISMATCH", fen, mine, theirs)
    print("perft depth {}: {} positions, {} mismatches".format(depth, count, bad))
    return bad


def check_self_play(games, seconds_per_move=0.02):
    """Play real games with the engine on both sides; every move is refereed."""
    illegal = 0
    results = {1: 0, 0: 0, -1: 0}       # white wins, draw, black wins
    total_moves = 0
    for g in range(games):
        board = chess.Board()
        pos = engine.Position(board.fen())
        searcher = engine.Searcher(time_per_move=seconds_per_move)
        while not board.is_game_over(claim_draw=True):
            result = searcher.search(pos)
            if result.move is None:
                break
            text = my_uci(pos, result.move)
            if text not in [m.uci() for m in board.legal_moves]:
                illegal += 1
                print("ILLEGAL", board.fen(), text)
                break
            board.push_uci(text)
            pos.make_move(result.move)
            total_moves += 1
            if board.halfmove_clock >= 100:
                break
        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            results[0] += 1
        elif outcome.winner == chess.WHITE:
            results[1] += 1
        else:
            results[-1] += 1
    print("self-play: {} games, {} moves, {} illegal".format(games, total_moves, illegal))
    print("  white {} / draw {} / black {}".format(results[1], results[0], results[-1]))
    return illegal


if __name__ == "__main__":
    start = time.time()
    bad = 0
    bad += check_move_lists(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
    bad += check_perft(40, 3)
    bad += check_self_play(6)
    print("total problems:", bad, "in {:.1f}s".format(time.time() - start))
