# A chess engine in Python, trained by playing itself

The engine from the video, in plain Python. No chess library, no numpy, nothing to install.

198 numbers make up everything it knows about chess: five material values, six
piece-square tables of 32 numbers, and one number for mobility. They all start at zero.
`train.py` fits them to the results of games the engine plays against itself.

## Files

- `engine.py` - the board (0x88), legal move generation, alpha-beta search with iterative
  deepening and quiescence, and the evaluation. Run it with no arguments for the perft suite.
- `selfplay.py` - the engine plays itself and writes the games out as JSONL.
- `train.py` - gradient descent on the game results, fitting the weights. Writes weights.json.
- `play.py` - play it in the terminal. `python3 play.py --movetime 0.5`
- `pgn.py` - SAN and PGN output.
- `bots.py` - a random mover and a greedy capture bot, for measuring strength.
- `arena.py` - matches between players, wins/draws/losses and a rough Elo gap.
- `verify.py` - referee tests against python-chess, which is used only as an oracle, never by
  the engine: random positions with identical legal move lists, perft counts, and self-play
  games checked move by move.
- `show_numbers.py` - prints every number the video puts on screen.
- `weights_zero.json` - the untrained engine: all zeros.
- `weights_material4.json` - the weights it plays with in the video.

## Run it

```
python3 engine.py                                    # perft, three suites, all exact
python3 play.py --movetime 0.5                       # play it
python3 selfplay.py --weights weights_zero.json --depth 1 --games 200 --out games.jsonl
python3 train.py --games games.jsonl --epochs 60 --lr 2 --freeze-pst --out weights_r1.json
python3 arena.py --a engine:weights_material4.json:0.5 --b greedy --games 20
```

## What it does not know

It has no opening book, no endgame knowledge, and no idea what a passed pawn is. It counts
material and looks a few moves ahead. That was enough to lose 1-0 to a person who plays
chess.com at about 1500, in 54 moves, which is the game in the video.
