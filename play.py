"""Play a game against the engine in the terminal.

    python3 play.py                  engine plays Black, 0.5s a move
    python3 play.py --movetime 1.5   give it more time
    python3 play.py --white          let it play White

Type a move as e2e4 or as Nf3, O-O, exd5, e8=Q. Other commands: undo, pgn, quit.
When the game ends, or when you quit, it writes game.pgn next to this file.
"""

import argparse
import datetime
import time

import engine
import pgn

FILES = "abcdefgh"
PROMOTIONS = {"q": engine.QUEEN, "r": engine.ROOK, "b": engine.BISHOP, "n": engine.KNIGHT}


def render(pos):
    lines = []
    for rank in range(7, -1, -1):
        row = []
        for file in range(8):
            p = pos.board[rank * 16 + file]
            if p == engine.EMPTY:
                row.append(".")
            else:
                letter = "pnbrqk"[engine.kind_of(p) - 1]
                row.append(letter.upper() if engine.color_of(p) == engine.WHITE else letter)
        lines.append("{}   {}".format(rank + 1, " ".join(row)))
    lines.append("    " + " ".join(FILES))
    return "\n".join(lines)


def parse_move(pos, text):
    """Accept e2e4, e7e8q, Nf3, O-O, exd5."""
    text = text.strip()
    if not text:
        return None
    legal = pos.legal_moves()
    if len(text) >= 4 and text[0] in FILES and text[1].isdigit() \
            and text[2] in FILES and text[3].isdigit():
        frm = engine.parse_square(text[0:2])
        to = engine.parse_square(text[2:4])
        promo = PROMOTIONS.get(text[4].lower(), 0) if len(text) > 4 else 0
        for move in legal:
            if move[0] == frm and move[1] == to and move[2] == promo:
                return move
        return None
    want = text.replace("+", "").replace("#", "")
    want = want.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    for move in legal:
        san = pgn.move_to_san(pos, move).replace("+", "").replace("#", "")
        if san.lower() == want.lower():
            return move
    return None


def game_over(pos):
    if not pos.legal_moves():
        return "checkmate" if pos.in_check(pos.side) else "stalemate"
    if pos.halfmove >= 100:
        return "fifty-move rule"
    return None


def write_pgn(path, sans, result, headers):
    body = []
    for i in range(0, len(sans), 2):
        pair = "{}. {}".format(i // 2 + 1, sans[i])
        if i + 1 < len(sans):
            pair += " " + sans[i + 1]
        body.append(pair)
    text = "".join('[{} "{}"]\n'.format(k, v) for k, v in headers.items())
    text += "\n" + " ".join(body) + " " + result + "\n"
    with open(path, "w") as handle:
        handle.write(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights_material4.json")
    ap.add_argument("--movetime", type=float, default=0.5, help="seconds the engine may think")
    ap.add_argument("--white", action="store_true", help="the engine plays White")
    ap.add_argument("--pgn", default="game.pgn")
    args = ap.parse_args()

    engine.load_weights(args.weights)
    human = engine.BLACK if args.white else engine.WHITE
    pos = engine.Position()
    searcher = engine.Searcher(time_per_move=args.movetime)
    sans, moves = [], []
    result = "*"

    print("Byte Bites chess engine")
    print("  weights {}   {} seconds a move".format(args.weights, args.movetime))
    print("  you are {}".format("White" if human == engine.WHITE else "Black"))
    print("  type e2e4 or Nf3; undo, pgn, quit\n")

    while True:
        over = game_over(pos)
        if over:
            if over == "checkmate":
                winner = "Black" if pos.side == engine.WHITE else "White"
                result = "0-1" if winner == "Black" else "1-0"
                print("Checkmate. {} wins.".format(winner))
            else:
                result = "1/2-1/2"
                print("Draw: {}.".format(over))
            break

        print(render(pos))
        if pos.in_check(pos.side):
            print("  (check)")
        print()

        if pos.side == human:
            started = time.time()
            text = input("your move: ").strip()
            if text.lower() in ("quit", "exit"):
                break
            if text.lower() == "pgn":
                print(write_pgn(args.pgn, sans, result, {}))
                continue
            if text.lower() == "undo":
                for _ in range(min(2, len(moves))):
                    pos.unmake_move()
                    moves.pop()
                    sans.pop()
                continue
            move = parse_move(pos, text)
            if move is None:
                print("  not a legal move, try again\n")
                continue
            print("  ({} seconds)".format(round(time.time() - started, 1)))
        else:
            found = searcher.search(pos)
            move = found.move
            print("engine: {}   depth {}   score {:+.2f}   {} positions   {} a second".format(
                pgn.move_to_san(pos, move), found.depth, found.score / 100.0,
                found.nodes, found.nps))

        sans.append(pgn.move_to_san(pos, move))
        moves.append(move)
        pos.make_move(move)
        print()

    headers = {
        "Event": "Byte Bites: human against the Python engine",
        "Site": "local terminal",
        "Date": datetime.date.today().strftime("%Y.%m.%d"),
        "White": "Jonathan" if human == engine.WHITE else "Byte Bites engine",
        "Black": "Byte Bites engine" if human == engine.WHITE else "Jonathan",
        "Result": result,
        "TimeControl": "-",
        "Engine": "weights {} at {}s a move".format(args.weights, args.movetime),
    }
    text = write_pgn(args.pgn, sans, result, headers)
    print("\n" + text)
    print("saved to " + args.pgn)


if __name__ == "__main__":
    main()
