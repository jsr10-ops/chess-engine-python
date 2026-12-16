"""Two reference opponents, so the engine's strength can be measured against something known.

random_bot: plays any legal move.
greedy_bot: takes the most valuable piece it can take; otherwise moves at random.
"""

import random

import engine

VALUE = {engine.PAWN: 100, engine.KNIGHT: 320, engine.BISHOP: 330,
         engine.ROOK: 500, engine.QUEEN: 900, engine.KING: 0}


def random_bot(pos, rng):
    moves = pos.legal_moves()
    return rng.choice(moves) if moves else None


def greedy_bot(pos, rng):
    moves = pos.legal_moves()
    if not moves:
        return None
    best, best_value = [], -1
    for move in moves:
        frm, to, promo = move
        victim = pos.board[to]
        value = VALUE[engine.kind_of(victim)] if victim else 0
        if promo:
            value += VALUE[promo]
        if value > best_value:
            best, best_value = [move], value
        elif value == best_value:
            best.append(move)
    return rng.choice(best)
