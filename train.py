"""Fit the evaluation weights to the results of the engine's own games.

For every position in every game we know who won that game. The evaluation is a
dot product between the weights and the position's features, so the job is to
pick weights that make the evaluation agree with the results: a position from a
game White won should score positive for White, and by about the right amount.

That is logistic regression, fitted by plain gradient descent. K is how many
centipawns of advantage correspond to a 3-in-4 chance of winning.
"""

import argparse
import json
import math
import random
import time
from array import array

import engine

K = 400.0
MOBILITY = 197
DIM = 198


def features(pos):
    """Which weights the position touches, and with what sign."""
    indices = array("H")
    signs = array("b")
    for sq in engine.SQUARES:
        p = pos.board[sq]
        if p == engine.EMPTY:
            continue
        kind = engine.kind_of(p)
        white = engine.color_of(p) == engine.WHITE
        sign = 1 if white else -1
        if kind != engine.KING:
            indices.append(kind - 1)
            signs.append(sign)
        indices.append(5 + (kind - 1) * 32 + engine.fold(sq if white else sq ^ 0x70))
        signs.append(sign)
    indices.append(MOBILITY)
    signs.append(pos.mobility_balance())
    return indices, signs


def build_dataset(path, sample_every=2, first_ply=6):
    index = array("H")
    sign = array("b")
    starts = array("I")
    labels = array("b")
    games = 0
    with open(path) as handle:
        for line in handle:
            game = json.loads(line)
            result = game["result"]
            if result == "1-0":
                label = 2
            elif result == "0-1":
                label = 0
            else:
                label = 1
            pos = engine.Position()
            ply = 0
            for move in game["moves"]:
                if ply >= first_ply and ply % sample_every == 0:
                    idx, sgn = features(pos)
                    starts.append(len(index))
                    index.extend(idx)
                    sign.extend(sgn)
                    labels.append(label)
                frm = engine.parse_square(move[0:2])
                to = engine.parse_square(move[2:4])
                promo = "nbrq".index(move[4]) + 2 if len(move) > 4 else 0
                pos.make_move((frm, to, promo))
                ply += 1
            games += 1
    starts.append(len(index))
    return index, sign, starts, labels, games


def center_pst(w):
    """Move the average of each piece-square table into that piece's material value.

    Without this, material and the mean of the square table say the same thing, and
    the regulariser shrinks both: the fit collapses instead of learning where pieces
    want to be. The shift leaves every evaluation identical.
    """
    for kind in range(1, 7):
        base = 5 + (kind - 1) * 32
        mean = sum(w[base:base + 32]) / 32.0
        for t in range(32):
            w[base + t] -= mean
        if kind <= 5:
            w[kind - 1] += mean


def score_position(w, index, sign, start, end):
    total = 0.0
    for i in range(start, end):
        total += w[index[i]] * sign[i]
    return total


def train(index, sign, starts, labels, epochs, lr, l2, w, rng, batch=512, log=None,
          freeze_pst=False):
    count = len(labels)
    order = list(range(count))
    history = []
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        grad = [0.0] * DIM
        loss = 0.0
        pending = 0
        for n in order:
            start, end = starts[n], starts[n + 1]
            s = score_position(w, index, sign, start, end)
            pred = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, s / K))))
            target = labels[n] / 2.0
            loss += -(target * math.log(max(pred, 1e-9)) + (1 - target) * math.log(max(1 - pred, 1e-9)))
            g = (target - pred) / K
            for i in range(start, end):
                if freeze_pst and 5 <= index[i] < MOBILITY:
                    continue
                grad[index[i]] += g * sign[i]
            pending += 1
            if pending == batch:
                for d in range(DIM):
                    w[d] += lr * grad[d] - lr * l2 * w[d]
                grad = [0.0] * DIM
                pending = 0
        if pending:
            for d in range(DIM):
                w[d] += lr * grad[d] - lr * l2 * w[d]
        center_pst(w)
        mean_loss = loss / count
        row = {"epoch": epoch, "loss": round(mean_loss, 5),
               "material": [round(w[i], 1) for i in range(5)],
               "mobility": round(w[MOBILITY], 2)}
        history.append(row)
        print("epoch {:3d}  loss {:.5f}  pawn {:6.1f} knight {:6.1f} bishop {:6.1f} "
              "rook {:6.1f} queen {:7.1f}  mobility {:5.2f}".format(
                  epoch, mean_loss, w[0], w[1], w[2], w[3], w[4], w[MOBILITY]), flush=True)
        if log:
            with open(log, "w") as fh:
                json.dump(history, fh, indent=1)
    return history


def to_weights(w):
    material = [0] + [round(w[i]) for i in range(0, 5)] + [0]
    pst = [[0] * 32 for _ in range(7)]
    for kind in range(1, 7):
        for t in range(32):
            pst[kind][t] = round(w[5 + (kind - 1) * 32 + t], 1)
    return {"material": material, "mobility": round(w[MOBILITY], 2), "pst": pst}


def from_weights(weights):
    w = [0.0] * DIM
    for kind in range(1, 6):
        w[kind - 1] = float(weights["material"][kind])
    for kind in range(1, 7):
        for t in range(32):
            w[5 + (kind - 1) * 32 + t] = float(weights["pst"][kind][t])
    w[MOBILITY] = float(weights["mobility"])
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True, help="jsonl file of self-play games")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--init", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default="")
    ap.add_argument("--sample-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--freeze-pst", action="store_true",
                    help="learn only material and mobility: the first thing a beginner learns")
    args = ap.parse_args()

    start = time.time()
    index, sign, starts, labels, games = build_dataset(args.games, args.sample_every)
    print("{} games, {} positions, {:.1f}s to load".format(games, len(labels), time.time() - start))

    if args.init:
        with open(args.init) as fh:
            w = from_weights(json.load(fh))
    else:
        w = [0.0] * DIM

    rng = random.Random(args.seed)
    train(index, sign, starts, labels, args.epochs, args.lr, args.l2, w, rng, log=args.log,
          freeze_pst=args.freeze_pst)
    weights = to_weights(w)
    engine.save_weights(args.out, weights)
    print("wrote " + args.out)
    print("material: " + json.dumps(weights["material"]))
    print("mobility: {}".format(weights["mobility"]))


if __name__ == "__main__":
    main()
