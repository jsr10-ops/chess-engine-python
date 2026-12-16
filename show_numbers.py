"""Every number the video puts on screen, printed by the program.

Run it once and the terminal is the shot: perft counts, how big the tree is,
how many positions the search actually visits, how deep it gets per second.
"""

import json
import statistics
import time

import engine

MIDGAME = "r2q1rk1/pp1bbppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 9"
OPENING = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def title(text):
    print("\n" + text)
    print("-" * len(text))


def main(weights="weights_material4.json"):
    engine.load_weights(weights)

    title("Perft: the legal move tree, counted")
    engine.run_perft_suite()

    title("How big the tree is, and how much of it the search visits")
    for depth in (2, 3, 4):
        pos = engine.Position(MIDGAME)
        start = time.time()
        leaves = engine.perft(pos, depth)
        perft_time = time.time() - start
        pos = engine.Position(MIDGAME)
        searcher = engine.Searcher()
        result = searcher.search_depth(pos, depth)
        print("depth {}: full tree {:>9d} positions ({:.2f}s)   alpha-beta visited {:>7d} "
              "({:.1f}% of it, quiescence included)".format(depth, leaves, perft_time,
                                                           result.nodes,
                                                           100.0 * result.nodes / leaves))

    title("Depth reached against the clock")
    for seconds in (0.25, 0.5, 1.0, 2.0, 3.0):
        depths, rates = [], []
        for fen in (OPENING, MIDGAME):
            pos = engine.Position(fen)
            searcher = engine.Searcher(time_per_move=seconds)
            result = searcher.search(pos)
            depths.append(result.depth)
            rates.append(result.nps)
        print("{:4.2f}s a move: depth {}   {:>6d} positions a second".format(
            seconds, depths, int(statistics.mean(rates))))

    title("The weights it learned")
    with open(weights) as handle:
        weights_data = json.load(handle)
    names = ["pawn", "knight", "bishop", "rook", "queen"]
    for name, value in zip(names, weights_data["material"][1:6]):
        print("  {:7s} {:>5}".format(name, value))
    print("  mobility {:>5} per square".format(weights_data["mobility"]))
    print("  queen is worth {:.1f} pawns".format(
        weights_data["material"][5] / weights_data["material"][1]))

    title("What training did, epoch by epoch")
    try:
        with open("train_log_material4.json") as handle:
            log = json.load(handle)
        for row in log[::10] + [log[-1]]:
            print("  epoch {:3d}  loss {:.4f}  pawn {:5.1f}  knight {:5.1f}  rook {:5.1f}  "
                  "queen {:5.1f}".format(row["epoch"], row["loss"], row["material"][0],
                                         row["material"][1], row["material"][3],
                                         row["material"][4]))
    except FileNotFoundError:
        print("  (no training log yet)")


if __name__ == "__main__":
    main()
