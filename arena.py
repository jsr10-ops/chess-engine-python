"""Play games between two players and count the result.

A player is written as:
    random                       any legal move
    greedy                       takes the most valuable piece it can
    engine:weights.json:0.05     the engine, 0.05 seconds a move
    engine:weights.json:d3       the engine, exactly 3 ply deep

Games are adjudicated: a side that is a rook or more of material ahead after
240 ply is awarded the win, and 100 quiet moves is a draw. Without that, two
weak players shuffle forever.
"""

import argparse
import json
import math
import os
import random
import time

import bots
import engine
import pgn
from uci_engine import UciEngine

CLASSIC = {engine.PAWN: 100, engine.KNIGHT: 320, engine.BISHOP: 330,
           engine.ROOK: 500, engine.QUEEN: 900, engine.KING: 0}


def material_balance(pos):
    total = 0
    for sq in engine.SQUARES:
        p = pos.board[sq]
        if p == engine.EMPTY or engine.kind_of(p) == engine.KING:
            continue
        value = CLASSIC[engine.kind_of(p)]
        total += value if engine.color_of(p) == engine.WHITE else -value
    return total


def uci_name(move):
    frm, to, promo = move
    text = engine.square_name(frm) + engine.square_name(to)
    return text + ("nbrq"[promo - 2] if promo else "")


def build(moves):
    pos = engine.Position()
    for move in moves:
        pos.make_move(move)
    return pos


def make_player(spec, rng):
    if spec == "random":
        return lambda moves: bots.random_bot(build(moves), rng)
    if spec == "greedy":
        return lambda moves: bots.greedy_bot(build(moves), rng)
    if spec.startswith("stockfish:"):
        _, elo, seconds = spec.split(":")
        uci = UciEngine("/tmp/stockfish/stockfish-ubuntu-x86-64-avx2",
                        elo=int(elo), movetime=float(seconds))

        def play_uci(moves):
            text = [uci_name(m) for m in moves]
            best = uci.best_move(text)
            if best in (None, "(none)"):
                return None
            frm = engine.parse_square(best[0:2])
            to = engine.parse_square(best[2:4])
            promo = "nbrq".index(best[4]) + 2 if len(best) > 4 else 0
            return (frm, to, promo)
        return play_uci
    if spec.startswith("engine:"):
        _, path, limit = spec.split(":")
        searcher = engine.Searcher(time_per_move=1.0)

        def play(moves):
            engine.load_weights(path)
            pos = build(moves)
            if limit.startswith("d"):
                return searcher.search_depth(pos, int(limit[1:])).move
            searcher.time_per_move = float(limit)
            return searcher.search(pos).move
        return play
    raise ValueError("unknown player: " + spec)


def play_game(white, black, max_plies=240, adjudicate=500):
    moves = []
    rng_free = random.Random(len(moves))
    while len(moves) < max_plies:
        pos = build(moves)
        legal = pos.legal_moves()
        if not legal:
            if pos.in_check(pos.side):
                winner = "0-1" if pos.side == engine.WHITE else "1-0"
                return moves, winner, "checkmate"
            return moves, "1/2-1/2", "stalemate"
        if pos.halfmove >= 100:
            return moves, "1/2-1/2", "fifty-move rule"
        move = (white if pos.side == engine.WHITE else black)(moves)
        if move not in legal:
            return moves, ("0-1" if pos.side == engine.WHITE else "1-0"), "illegal move"
        moves.append(move)
        balance = material_balance(build(moves))
        if abs(balance) >= adjudicate:
            return moves, ("1-0" if balance > 0 else "0-1"), "material"
    balance = material_balance(build(moves))
    if abs(balance) >= 200:
        return moves, ("1-0" if balance > 0 else "0-1"), "material at move limit"
    return moves, "1/2-1/2", "move limit"


def elo_gap(score, games):
    """Rough Elo difference for a score, plus a one-sigma spread from the game count."""
    if score <= 0 or score >= 1:
        return None
    gap = -400 * math.log10(1 / score - 1)
    sigma = 400 / math.log(10) * math.sqrt(score * (1 - score) / games)
    return round(gap), round(sigma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pgn-dir", default="")
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--adjudicate", type=int, default=500)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    player_a = make_player(args.a, rng)
    player_b = make_player(args.b, rng)
    wins = draws = losses = 0
    details = []
    start = time.time()
    if args.pgn_dir:
        os.makedirs(args.pgn_dir, exist_ok=True)
    for game in range(args.games):
        a_is_white = game % 2 == 0
        white, black = (player_a, player_b) if a_is_white else (player_b, player_a)
        moves, result, reason = play_game(white, black, args.max_plies, args.adjudicate)
        if result == "1/2-1/2":
            draws += 1
            outcome = "draw"
        elif (result == "1-0") == a_is_white:
            wins += 1
            outcome = "win"
        else:
            losses += 1
            outcome = "loss"
        details.append({"game": game + 1, "a_white": a_is_white, "result": result,
                        "reason": reason, "plies": len(moves), "outcome": outcome})
        if args.pgn_dir:
            headers = {"Event": "Byte Bites engine test", "Site": "local",
                       "Date": "2026.12.16", "Round": str(game + 1),
                       "White": args.label_a if a_is_white else args.label_b,
                       "Black": args.label_b if a_is_white else args.label_a,
                       "Result": result}
            text, _ = pgn.game_to_pgn(moves, headers)
            with open(os.path.join(args.pgn_dir, "game{:03d}.pgn".format(game + 1)), "w") as fh:
                fh.write(text)
        print("game {:3d}: {} in {:3d} ply ({})".format(game + 1, outcome, len(moves), reason))

    score = (wins + 0.5 * draws) / args.games
    gap = elo_gap(score, args.games)
    summary = {
        "a": args.a, "b": args.b, "games": args.games,
        "wins": wins, "draws": draws, "losses": losses,
        "score": round(score, 3),
        "elo_gap": gap[0] if gap else None,
        "elo_sigma": gap[1] if gap else None,
        "seconds": round(time.time() - start, 1),
        "details": details,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=1))
    print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "details"}))


if __name__ == "__main__":
    main()
