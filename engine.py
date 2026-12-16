"""
A chess engine in plain Python. No chess library, no numpy, nothing to install.

Board: 0x88, 128 squares. A square is off the board if (square & 0x88) != 0.
Pieces: 1..6 = white pawn, knight, bishop, rook, queen, king
        7..12 = black pawn, knight, bishop, rook, queen, king
        0 = empty
Moves: a tuple (from_square, to_square, promotion_kind); promotion_kind is 0
       when the move is not a promotion.

The engine knows nothing about chess values until weights.json is loaded.
With no file, every weight is zero and the evaluation always returns 0.
"""

import json
import time

EMPTY = 0
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6
WHITE, BLACK = 0, 1

KNIGHT_OFFSETS = (33, 31, 18, 14, -14, -18, -31, -33)
BISHOP_DIRS = (17, 15, -15, -17)
ROOK_DIRS = (16, 1, -1, -16)
KING_DIRS = (17, 16, 15, 1, -1, -15, -16, -17)

CASTLE_WK, CASTLE_WQ, CASTLE_BK, CASTLE_BQ = 1, 2, 4, 8

SQUARES = [s for s in range(128) if not s & 0x88]

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

FEN_PIECES = {"p": PAWN, "n": KNIGHT, "b": BISHOP, "r": ROOK, "q": QUEEN, "k": KING}

PIECE_NAMES = {PAWN: "pawn", KNIGHT: "knight", BISHOP: "bishop",
               ROOK: "rook", QUEEN: "queen", KING: "king"}


def piece(color, kind):
    return kind if color == WHITE else kind + 6


def color_of(p):
    return WHITE if p <= 6 else BLACK


def kind_of(p):
    return p if p <= 6 else p - 6


def square_name(sq):
    return "abcdefgh"[sq & 7] + str((sq >> 4) + 1)


def parse_square(name):
    return "abcdefgh".index(name[0]) + 16 * (int(name[1]) - 1)


# ---------------------------------------------------------------- weights
#
# The evaluation is a dot product between these numbers and the position.
# Every one of them is learned in train.py; the file starts out all zeros.
# A piece-square table is stored once per piece, folded across the board
# left-to-right, so it has 8 ranks x 4 files = 32 numbers.

EMPTY_WEIGHTS = {
    "material": [0, 0, 0, 0, 0, 0, 0],
    "mobility": 0,
    "pst": [[0] * 32 for _ in range(7)],
}

MATERIAL = list(EMPTY_WEIGHTS["material"])
MOBILITY_WEIGHT = 0
PST = [[0] * 128 for _ in range(7)]        # indexed by 0x88 square, white's side


def fold(sq):
    """Table index of a white square: rank and the file folded onto a-d."""
    return (sq >> 4) * 4 + min(sq & 7, 7 - (sq & 7))


def load_weights(path):
    """Read weights.json into the tables the search uses."""
    global MATERIAL, MOBILITY_WEIGHT, PST
    with open(path) as handle:
        weights = json.load(handle)
    MATERIAL = list(weights["material"])
    MOBILITY_WEIGHT = weights["mobility"]
    PST = [[0] * 128 for _ in range(7)]
    for kind in range(1, 7):
        table = weights["pst"][kind]
        for sq in SQUARES:
            PST[kind][sq] = table[fold(sq)]


def save_weights(path, weights):
    with open(path, "w") as handle:
        json.dump(weights, handle, indent=1)


def pst_value(p, sq):
    """What piece p on square sq is worth, material plus square, white-positive.

    The tables are written from white's side, so a black piece is looked up on
    the square it would stand on if the board were flipped.
    """
    if color_of(p) == BLACK:
        sq ^= 0x70
    return MATERIAL[kind_of(p)] + PST[kind_of(p)][sq]


# Castling rights that survive a piece leaving or arriving on a square.
CASTLE_MASK = [15] * 128
CASTLE_MASK[parse_square("e1")] = 15 - (CASTLE_WK | CASTLE_WQ)
CASTLE_MASK[parse_square("h1")] = 15 - CASTLE_WK
CASTLE_MASK[parse_square("a1")] = 15 - CASTLE_WQ
CASTLE_MASK[parse_square("e8")] = 15 - (CASTLE_BK | CASTLE_BQ)
CASTLE_MASK[parse_square("h8")] = 15 - CASTLE_BK
CASTLE_MASK[parse_square("a8")] = 15 - CASTLE_BQ


class Position:
    """The board, who is to move, castling rights, en passant square."""

    def __init__(self, fen=START_FEN):
        self.board = [EMPTY] * 128
        self.side = WHITE
        self.castling = 0
        self.ep = -1
        self.halfmove = 0
        self.fullmove = 1
        self.king_sq = [0, 0]
        self.psq = 0            # running score, white-positive, kept up to date
        self.state = []         # saved state, one entry per move made
        self.set_fen(fen)

    # ------------------------------------------------------------ FEN

    def set_fen(self, fen):
        parts = fen.split()
        self.board = [EMPTY] * 128
        rank, file = 7, 0
        for ch in parts[0]:
            if ch == "/":
                rank -= 1
                file = 0
            elif ch.isdigit():
                file += int(ch)
            else:
                color = WHITE if ch.isupper() else BLACK
                kind = FEN_PIECES[ch.lower()]
                sq = rank * 16 + file
                self.board[sq] = piece(color, kind)
                if kind == KING:
                    self.king_sq[color] = sq
                file += 1
        self.side = WHITE if parts[1] == "w" else BLACK
        self.castling = 0
        for ch, bit in (("K", CASTLE_WK), ("Q", CASTLE_WQ), ("k", CASTLE_BK), ("q", CASTLE_BQ)):
            if ch in parts[2]:
                self.castling |= bit
        self.ep = -1 if parts[3] == "-" else parse_square(parts[3])
        self.halfmove = int(parts[4])
        self.fullmove = int(parts[5])
        self.psq = 0
        for sq in SQUARES:
            p = self.board[sq]
            if p != EMPTY:
                self.psq += pst_value(p, sq) if color_of(p) == WHITE else -pst_value(p, sq)

    def fen(self):
        rows = []
        for rank in range(7, -1, -1):
            row, empty = "", 0
            for file in range(8):
                p = self.board[rank * 16 + file]
                if p == EMPTY:
                    empty += 1
                    continue
                if empty:
                    row += str(empty)
                    empty = 0
                ch = "pnbrqk"[kind_of(p) - 1]
                row += ch.upper() if color_of(p) == WHITE else ch
            rows.append(row + (str(empty) if empty else ""))
        rights = "".join(ch for ch, bit in (("K", CASTLE_WK), ("Q", CASTLE_WQ),
                                            ("k", CASTLE_BK), ("q", CASTLE_BQ))
                         if self.castling & bit)
        ep = "-" if self.ep < 0 else square_name(self.ep)
        return "{} {} {} {} {} {}".format("/".join(rows), "w" if self.side == WHITE else "b",
                                          rights or "-", ep, self.halfmove, self.fullmove)

    # ------------------------------------------------------------ attacks

    def is_attacked(self, sq, by_color):
        """Is square sq attacked by any piece of by_color?"""
        board = self.board
        if by_color == WHITE:
            for d in (-17, -15):
                s = sq + d
                if not s & 0x88 and board[s] == PAWN:
                    return True
        else:
            for d in (17, 15):
                s = sq + d
                if not s & 0x88 and board[s] == PAWN + 6:
                    return True
        knight = piece(by_color, KNIGHT)
        for d in KNIGHT_OFFSETS:
            s = sq + d
            if not s & 0x88 and board[s] == knight:
                return True
        king = piece(by_color, KING)
        for d in KING_DIRS:
            s = sq + d
            if not s & 0x88 and board[s] == king:
                return True
        bishop, queen = piece(by_color, BISHOP), piece(by_color, QUEEN)
        for d in BISHOP_DIRS:
            s = sq + d
            while not s & 0x88:
                p = board[s]
                if p != EMPTY:
                    if p == bishop or p == queen:
                        return True
                    break
                s += d
        rook = piece(by_color, ROOK)
        for d in ROOK_DIRS:
            s = sq + d
            while not s & 0x88:
                p = board[s]
                if p != EMPTY:
                    if p == rook or p == queen:
                        return True
                    break
                s += d
        return False

    def in_check(self, color):
        return self.is_attacked(self.king_sq[color], color ^ 1)

    # ------------------------------------------------------------ move generation

    def generate_moves(self, captures_only=False):
        """Every pseudo-legal move for the side to move. Legality is checked after."""
        moves = []
        board = self.board
        side = self.side
        forward = 16 if side == WHITE else -16
        last_rank = 7 if side == WHITE else 0
        start_rank = 1 if side == WHITE else 6
        for frm in SQUARES:
            p = board[frm]
            if p == EMPTY or color_of(p) != side:
                continue
            kind = kind_of(p)
            if kind == PAWN:
                to = frm + forward
                if not to & 0x88 and board[to] == EMPTY:
                    if (to >> 4) == last_rank:
                        for promo in (QUEEN, ROOK, BISHOP, KNIGHT):
                            moves.append((frm, to, promo))
                    elif not captures_only:
                        moves.append((frm, to, 0))
                        if (frm >> 4) == start_rank and board[frm + 2 * forward] == EMPTY:
                            moves.append((frm, frm + 2 * forward, 0))
                for d in (forward - 1, forward + 1):
                    to = frm + d
                    if to & 0x88:
                        continue
                    target = board[to]
                    if target != EMPTY and color_of(target) != side:
                        if (to >> 4) == last_rank:
                            for promo in (QUEEN, ROOK, BISHOP, KNIGHT):
                                moves.append((frm, to, promo))
                        else:
                            moves.append((frm, to, 0))
                    elif to == self.ep:
                        moves.append((frm, to, 0))
            elif kind == KNIGHT or kind == KING:
                for d in (KNIGHT_OFFSETS if kind == KNIGHT else KING_DIRS):
                    to = frm + d
                    if to & 0x88:
                        continue
                    target = board[to]
                    if target == EMPTY:
                        if not captures_only:
                            moves.append((frm, to, 0))
                    elif color_of(target) != side:
                        moves.append((frm, to, 0))
            else:
                dirs = BISHOP_DIRS if kind == BISHOP else ROOK_DIRS if kind == ROOK else KING_DIRS
                for d in dirs:
                    to = frm + d
                    while not to & 0x88:
                        target = board[to]
                        if target == EMPTY:
                            if not captures_only:
                                moves.append((frm, to, 0))
                        else:
                            if color_of(target) != side:
                                moves.append((frm, to, 0))
                            break
                        to += d
        if not captures_only:
            self.add_castling(moves)
        return moves

    def add_castling(self, moves):
        board = self.board
        side = self.side
        enemy = side ^ 1
        home = 4 if side == WHITE else 116
        if self.king_sq[side] != home or self.is_attacked(home, enemy):
            return
        rook = piece(side, ROOK)
        if side == WHITE:
            if self.castling & CASTLE_WK and board[5] == EMPTY and board[6] == EMPTY:
                if board[7] == rook and not self.is_attacked(5, enemy) and not self.is_attacked(6, enemy):
                    moves.append((4, 6, 0))
            if self.castling & CASTLE_WQ and board[3] == EMPTY and board[2] == EMPTY and board[1] == EMPTY:
                if board[0] == rook and not self.is_attacked(3, enemy) and not self.is_attacked(2, enemy):
                    moves.append((4, 2, 0))
        else:
            if self.castling & CASTLE_BK and board[117] == EMPTY and board[118] == EMPTY:
                if board[119] == rook and not self.is_attacked(117, enemy) and not self.is_attacked(118, enemy):
                    moves.append((116, 118, 0))
            if self.castling & CASTLE_BQ and board[115] == EMPTY and board[114] == EMPTY and board[113] == EMPTY:
                if board[112] == rook and not self.is_attacked(115, enemy) and not self.is_attacked(114, enemy):
                    moves.append((116, 114, 0))

    def legal_moves(self, captures_only=False):
        """Pseudo-legal moves filtered by: the mover may not leave its own king in check."""
        legal = []
        for move in self.generate_moves(captures_only):
            self.make_move(move)
            if not self.in_check(self.side ^ 1):
                legal.append(move)
            self.unmake_move()
        return legal

    def is_capture(self, move):
        frm, to, promo = move
        if self.board[to] != EMPTY:
            return True
        return kind_of(self.board[frm]) == PAWN and to == self.ep

    # ------------------------------------------------------------ make / unmake

    def make_move(self, move):
        frm, to, promo = move
        board = self.board
        mover = board[frm]
        color = self.side
        sign = 1 if color == WHITE else -1
        kind = kind_of(mover)
        cap_sq = to
        captured = board[to]
        if kind == PAWN and to == self.ep and captured == EMPTY:
            cap_sq = to - 16 if color == WHITE else to + 16
            captured = board[cap_sq]
        self.state.append((move, captured, cap_sq, self.castling, self.ep, self.halfmove, self.psq))

        self.psq -= sign * pst_value(mover, frm)
        if captured:
            self.psq += sign * pst_value(captured, cap_sq)
            board[cap_sq] = EMPTY
        board[to] = piece(color, promo) if promo else mover
        board[frm] = EMPTY
        self.psq += sign * pst_value(board[to], to)

        if kind == KING:
            self.king_sq[color] = to
            if abs(to - frm) == 2:                      # castling: the rook jumps too
                rook_from, rook_to = (frm + 3, frm + 1) if to > frm else (frm - 4, frm - 1)
                rook = board[rook_from]
                self.psq -= sign * pst_value(rook, rook_from)
                board[rook_to] = rook
                board[rook_from] = EMPTY
                self.psq += sign * pst_value(rook, rook_to)

        self.castling &= CASTLE_MASK[frm] & CASTLE_MASK[to]
        self.ep = (frm + to) // 2 if kind == PAWN and abs(to - frm) == 32 else -1
        self.halfmove = 0 if (kind == PAWN or captured) else self.halfmove + 1
        if color == BLACK:
            self.fullmove += 1
        self.side = color ^ 1

    def unmake_move(self):
        move, captured, cap_sq, castling, ep, halfmove, psq = self.state.pop()
        frm, to, promo = move
        board = self.board
        color = self.side ^ 1
        kind = kind_of(board[to])
        board[frm] = piece(color, PAWN) if promo else board[to]
        board[to] = EMPTY
        if kind == KING:
            self.king_sq[color] = frm
            if abs(to - frm) == 2:
                rook_from, rook_to = (frm + 3, frm + 1) if to > frm else (frm - 4, frm - 1)
                board[rook_from] = board[rook_to]
                board[rook_to] = EMPTY
        if captured:
            board[cap_sq] = captured
        self.castling = castling
        self.ep = ep
        self.halfmove = halfmove
        self.psq = psq
        if color == BLACK:
            self.fullmove -= 1
        self.side = color

    # ------------------------------------------------------------ features

    def mobility_balance(self):
        """White's visible squares minus Black's: one pass over the board."""
        board = self.board
        total = 0
        for frm in SQUARES:
            p = board[frm]
            if p == EMPTY:
                continue
            color = color_of(p)
            sign = 1 if color == WHITE else -1
            kind = kind_of(p)
            if kind == KNIGHT:
                for d in KNIGHT_OFFSETS:
                    to = frm + d
                    if not to & 0x88 and (board[to] == EMPTY or color_of(board[to]) != color):
                        total += sign
            elif kind == PAWN:
                forward = 16 if color == WHITE else -16
                to = frm + forward
                if not to & 0x88 and board[to] == EMPTY:
                    total += sign
                for d in (forward - 1, forward + 1):
                    to = frm + d
                    if not to & 0x88 and board[to] != EMPTY and color_of(board[to]) != color:
                        total += sign
            elif kind != KING:
                dirs = BISHOP_DIRS if kind == BISHOP else ROOK_DIRS if kind == ROOK else KING_DIRS
                for d in dirs:
                    to = frm + d
                    while not to & 0x88:
                        target = board[to]
                        if target == EMPTY:
                            total += sign
                        else:
                            if color_of(target) != color:
                                total += sign
                            break
                        to += d
        return total


def evaluate(pos):
    """Score the position for the side to move, in centipawns."""
    score = pos.psq + MOBILITY_WEIGHT * pos.mobility_balance()
    return score if pos.side == WHITE else -score


# ---------------------------------------------------------------- search

MATE = 100000
INF = 1000000


class TimeUp(Exception):
    pass


class SearchResult:
    def __init__(self, move, score, depth, nodes, seconds, info):
        self.move = move
        self.score = score
        self.depth = depth
        self.nodes = nodes
        self.seconds = seconds
        self.info = info

    @property
    def nps(self):
        return int(self.nodes / self.seconds) if self.seconds > 0 else 0


class Searcher:
    """Alpha-beta pruning with iterative deepening, move ordering and quiescence."""

    def __init__(self, time_per_move=1.0, max_depth=64, use_quiescence=True):
        self.time_per_move = time_per_move
        self.max_depth = max_depth
        self.use_quiescence = use_quiescence
        self.killers = [[None, None] for _ in range(64)]
        self.nodes = 0
        self.deadline = float("inf")

    # -- the two ways to ask for a move: by clock, or by depth

    def search(self, pos):
        self.nodes = 0
        self.killers = [[None, None] for _ in range(64)]
        start = time.time()
        self.deadline = start + self.time_per_move
        best_move, best_score, reached, info = None, 0, 0, []
        base = len(pos.state)
        for depth in range(1, self.max_depth + 1):
            try:
                scored = self.root(pos, depth)
            except TimeUp:
                while len(pos.state) > base:      # a search that ran out of time
                    pos.unmake_move()             # must leave the board as it found it
                break
            if not scored:                        # checkmate or stalemate: no move to make
                break
            score, move = scored[0]
            best_move, best_score, reached = move, score, depth
            info.append((depth, score, self.nodes, round(time.time() - start, 3)))
            if abs(score) > MATE - 1000:
                break
            if time.time() - start > 0.5 * self.time_per_move:
                break                             # no time to start another depth properly
        return SearchResult(best_move, best_score, reached, self.nodes, time.time() - start, info)

    def search_depth(self, pos, depth):
        """Search exactly this deep: deterministic, used for training games."""
        self.nodes = 0
        self.killers = [[None, None] for _ in range(64)]
        self.deadline = float("inf")
        start = time.time()
        scored = self.root(pos, depth)
        best = scored[0] if scored else (0, None)
        return SearchResult(best[1], best[0], depth, self.nodes, time.time() - start, [])

    def root(self, pos, depth):
        """Every root move with its score, best first."""
        scored = []
        moves = pos.legal_moves()
        self.order(pos, moves, 0)
        alpha = -INF
        for move in moves:
            pos.make_move(move)
            score = -self.negamax(pos, depth - 1, -INF, -alpha, 1)
            pos.unmake_move()
            scored.append((score, move))
            if score > alpha:
                alpha = score
        scored.sort(key=lambda item: -item[0])
        return scored

    def negamax(self, pos, depth, alpha, beta, ply):
        self.nodes += 1
        if not self.nodes & 1023 and time.time() > self.deadline:
            raise TimeUp
        if depth <= 0:
            return self.quiescence(pos, alpha, beta, ply, 4) if self.use_quiescence else evaluate(pos)
        moves = pos.legal_moves()
        if not moves:
            return -MATE + ply if pos.in_check(pos.side) else 0
        self.order(pos, moves, ply)
        best = -INF
        for move in moves:
            pos.make_move(move)
            score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1)
            pos.unmake_move()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if not pos.is_capture(move):
                            self.killers[ply][1] = self.killers[ply][0]
                            self.killers[ply][0] = move
                        break
        return best

    def quiescence(self, pos, alpha, beta, ply, qdepth):
        """Keep searching captures until the position is quiet, so we never stop mid-trade."""
        self.nodes += 1
        if not self.nodes & 1023 and time.time() > self.deadline:
            raise TimeUp
        stand = evaluate(pos)
        if qdepth <= 0 or stand >= beta:
            return beta
        if stand > alpha:
            alpha = stand
        moves = pos.legal_moves(captures_only=True)
        self.order(pos, moves, ply)
        for move in moves:
            pos.make_move(move)
            score = -self.quiescence(pos, -beta, -alpha, ply + 1, qdepth - 1)
            pos.unmake_move()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def order(self, pos, moves, ply):
        """Captures first, biggest victim first, then the moves that caused cutoffs last time."""
        board = pos.board
        scored = []
        for move in moves:
            frm, to, promo = move
            victim = board[to]
            attacker = board[frm]
            if promo:
                score = 900000 + MATERIAL[promo]
            elif victim != EMPTY:
                score = 800000 + 10 * MATERIAL[kind_of(victim)] - MATERIAL[kind_of(attacker)]
            elif kind_of(attacker) == PAWN and to == pos.ep:
                score = 800000
            elif move == self.killers[ply][0]:
                score = 700000
            elif move == self.killers[ply][1]:
                score = 600000
            else:
                sign = 0x70 if color_of(attacker) == BLACK else 0
                score = PST[kind_of(attacker)][to ^ sign] - PST[kind_of(attacker)][frm ^ sign]
            scored.append((score, move))
        scored.sort(key=lambda item: -item[0])
        moves[:] = [move for _, move in scored]


# ---------------------------------------------------------------- perft

def perft(pos, depth):
    """Count the leaf nodes of the legal move tree: the move generator's unit test."""
    if depth == 0:
        return 1
    total = 0
    for move in pos.legal_moves():
        pos.make_move(move)
        total += perft(pos, depth - 1)
        pos.unmake_move()
    return total


PERFT_SUITE = [
    ("startpos", START_FEN, [20, 400, 8902, 197281]),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", [48, 2039, 97862]),
    ("endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2812, 43238]),
]


def run_perft_suite():
    ok = True
    for name, fen, counts in PERFT_SUITE:
        for depth, expected in enumerate(counts, start=1):
            pos = Position(fen)
            start = time.time()
            got = perft(pos, depth)
            seconds = time.time() - start
            good = got == expected
            ok = ok and good
            print("{:9s} depth {}  {:>9d} nodes  expected {:>9d}  {}  {:.2f}s".format(
                name, depth, got, expected, "ok" if good else "MISMATCH", seconds))
    return ok


if __name__ == "__main__":
    print("perft:")
    run_perft_suite()
