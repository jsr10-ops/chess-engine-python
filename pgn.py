"""Turn moves into SAN and games into PGN, so a game played here can be read anywhere."""

import engine

PIECE_LETTER = {engine.KNIGHT: "N", engine.BISHOP: "B", engine.ROOK: "R",
                engine.QUEEN: "Q", engine.KING: "K"}


def move_to_san(pos, move):
    frm, to, promo = move
    p = pos.board[frm]
    kind = engine.kind_of(p)
    if kind == engine.KING and abs(to - frm) == 2:
        san = "O-O" if to > frm else "O-O-O"
    else:
        capture = pos.is_capture(move)
        if kind == engine.PAWN:
            san = (engine.square_name(frm)[0] + "x") if capture else ""
            san += engine.square_name(to)
            if promo:
                san += "=" + PIECE_LETTER[promo]
        else:
            san = PIECE_LETTER[kind]
            rivals = [m for m in pos.legal_moves()
                      if m[1] == to and m[0] != frm and engine.kind_of(pos.board[m[0]]) == kind]
            if rivals:
                same_file = [m for m in rivals if (m[0] & 7) == (frm & 7)]
                if not same_file:
                    san += engine.square_name(frm)[0]
                elif len({m[0] >> 4 for m in rivals}) < 2:
                    san += engine.square_name(frm)[1]
                else:
                    san += engine.square_name(frm)
            if capture:
                san += "x"
            san += engine.square_name(to)
    pos.make_move(move)
    if pos.in_check(pos.side):
        san += "#" if not pos.legal_moves() else "+"
    pos.unmake_move()
    return san


def game_to_pgn(moves, headers):
    """moves: a list of (from, to, promo) tuples; headers: a dict of PGN tags."""
    pos = engine.Position()
    sans = []
    for move in moves:
        sans.append(move_to_san(pos, move))
        pos.make_move(move)
    lines = ['[{} "{}"]'.format(k, v) for k, v in headers.items()]
    body = []
    for i in range(0, len(sans), 2):
        number = i // 2 + 1
        pair = "{}.".format(number)
        body.append("{}. {} {}".format(number, sans[i], sans[i + 1] if i + 1 < len(sans) else "").strip())
    text = "\n".join(lines) + "\n\n"
    line = ""
    for chunk in body:
        if len(line) + len(chunk) > 78:
            text += line + "\n"
            line = ""
        line += chunk + " "
    text += line.strip() + "\n"
    return text, sans
