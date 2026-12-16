"""The engine plays itself, and every game is written down for training.

Moves are chosen from the root moves within --margin centipawns of the best
one, at random, so that two games are never the same game.
"""

import argparse
import json
import random
import time

import engine

CLASSIC = {engine.PAWN: 100, engine.KNIGHT: 320, engine.BISHOP: 330,
           engine.ROOK: 500, engine.QUEEN: 900, engine.KING: 0}


def material_balance(pos):
    total = 0
    for sq in engine.SQUARES:
        p = pos.board[sq]
        if p == engine.EMPTY or engine.kind_of(p) == engine.KING:
            continue
        total += CLASSIC[engine.kind_of(p)] * (1 if engine.color_of(p) == engine.WHITE else -1)
    return total


def play_one(searcher, depth, margin, rng, max_plies):
    pos = engine.Position()
    moves = []
    while len(moves) < max_plies:
        scored = searcher.root(pos, depth)
        if not scored:
            if pos.in_check(pos.side):
                return moves, ("0-1" if pos.side == engine.WHITE else "1-0"), "checkmate"
            return moves, "1/2-1/2", "stalemate"
        best = scored[0][0]
        choices = [move for score, move in scored if score >= best - margin]
        move = rng.choice(choices)
        pos.make_move(move)
        moves.append(move)
        if pos.halfmove >= 100:
            return moves, "1/2-1/2", "fifty-move rule"
    balance = material_balance(pos)
    if abs(balance) >= 200:
        return moves, ("1-0" if balance > 0 else "0-1"), "material at move limit"
    return moves, "1/2-1/2", "move limit"


def uci(move):
    frm, to, promo = move
    text = engine.square_name(frm) + engine.square_name(to)
    return text + ("nbrq"[promo - 2] if promo else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--margin", type=int, default=40)
    ap.add_argument("--max-plies", type=int, default=140)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    engine.load_weights(args.weights)
    searcher = engine.Searcher()
    rng = random.Random(args.seed)
    mode = "a" if args.append else "w"
    start = time.time()
    with open(args.out, mode) as out:
        for game in range(args.games):
            moves, result, reason = play_one(searcher, args.depth, args.margin, rng, args.max_plies)
            out.write(json.dumps({"moves": [uci(m) for m in moves], "result": result,
                                  "reason": reason, "depth": args.depth}) + "\n")
            out.flush()
            print("game {:4d}  {:3d} ply  {}  {}   {:.1f}s elapsed".format(
                game + 1, len(moves), result, reason, time.time() - start))


if __name__ == "__main__":
    main()
