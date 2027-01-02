# BabuEgo

A UCI chess engine written from scratch in C# (.NET 8), the successor of the author's earlier engine Ynode.

Developed by Orhan Öztürk with AI assistance.

## Status

Version **009**, the first one under this name. See [CHANGELOG.md](CHANGELOG.md)
for what each version contains, and the release notes below for its test results.

**Board and moves**
- Bitboards with magic bitboard sliders, make/unmake, incremental Zobrist hashing
- Pseudo-legal move generation (noisy and quiet moves separately), verified with perft
- Single-move checks (`IsPseudoLegal`) for TT moves and killers, cross-checked against the generator

**Search**
- Iterative deepening, alpha-beta (negamax, fail-soft), quiescence search
- Check extension, fifty-move rule, repetition detection (game history + search path)
- Transposition table: 1 MB – 64 GB, lock-free entries ready for several threads; also used in quiescence
- Principal variation search (zero window for every move after the first)
- Aspiration windows (from depth 4, ±25, widened on fail low / high)
- Null move pruning (R = 3 + depth / 4 + up to 3 for an evaluation far above beta)
- Late move reductions (logarithmic table, adjusted by history and by an "improving" flag; losing captures too;
  re-searched at full depth if the move beats alpha)
- Shallow-node pruning: reverse futility, futility, late move pruning, SEE pruning
- Static exchange evaluation (SEE), cross-checked against a brute-force exchange search
- A stopped iteration still counts: a root move proven better than the previous best is played

**Move ordering**
- Staged move generation: TT move → PV move → good captures (MVV-LVA, SEE >= 0) → killers →
  counter move → quiet moves → losing captures
- Quiescence skips losing captures (SEE < 0)
- Killer moves (two per ply), counter moves
- Quiet move score: from-to history + continuation history (one and two plies back);
  bonus for the cutoff move, penalty for the quiet moves tried before it, gravity-bounded scores

**Evaluation**
- Own NNUE, 768 → 32x2 → 16 → 16 → 1, trained only on the engine's own games, see [docs/NNUE.md](docs/NNUE.md)
- Integer evaluation (int16 accumulator, int8 layers) with SSE4.1 or AVX2, accumulators updated incrementally
- The network is embedded in the released exe; it is not in the repository. Without it: material only

**Time control**
- movetime, wtime/btime/winc/binc/movestogo, infinite

**Strength** (each version tested against the previous one, 5 s + 0.5 s; 008: 10 s + 0.1 s)

| Version | vs previous | Elo |
|---|---|---|
| 009 | 008 | not played directly, see the release notes |
| 008 | 007 | +18 ± 12 |
| 007 | 006 | +173 ± 91 |
| 006 | 005 | +35 ± 45 |
| 005 | 004 | +147 ± 79 |
| 004 | 003 | +134 ± 43 |
| 003 | 002 | +176 ± 62 |
| 002 | 001 | +195 ± 69 |
| 001 | material only | +52 ± 68 |

**Planned next**: further search improvements, then a larger own network trained on new games of this version.

## Using the engine

Download `BabuEgo.exe` from the [Releases](../../releases) page (from version 009 on), or build it
as described below, and add it to a chess GUI
(Arena, Cute Chess, BanksiaGUI, ...) as a **UCI** engine.

Requires the [.NET 8 Desktop Runtime](https://dotnet.microsoft.com/download/dotnet/8.0) (x64).

UCI options: `Hash` (MB, default 16), `MoveOverhead` (ms, default 30), `EvalFile` (network file; default `<embedded>`: the network inside the exe; `<material>`: no network).

Besides the standard UCI commands the engine understands these debug commands:

| Command         | Effect                                                      |
|-----------------|-------------------------------------------------------------|
| `d`             | print the current position and its FEN                      |
| `perft N`       | count leaf nodes to depth N, per move                       |
| `bench [depth]` | search fixed positions (default depth 5), print total nodes |

## Building

Open `BabuEgo.sln` in Visual Studio 2022 and build in **Release**, or:

```
dotnet publish BabuEgo -c Release -r win-x64 --self-contained false -p:PublishSingleFile=true
```

The repository contains no network: a build from source evaluates material only, unless a network file is
put into `BabuEgo/Net/` before building or given with `EvalFile`.

Started from a console it opens a small window; started by a GUI (input redirected) it speaks UCI.

## License

GNU General Public License v3.0, see [LICENSE.txt](LICENSE.txt).

## Versions

Versions are numbered 001, 002, ... The same number is used for the git tag and release
(`BabuEgo_009`) and the UCI name (`id name BabuEgo 009`). The development versions 001 – 008
have the git tags `dev_001` – `dev_008`.

## Release notes

All versions, newest first.

### 009

First version under the name BabuEgo: the engine's own neural network, evaluated with integers,
and a stronger null move.

#### Changes
- Evaluation by the engine's own NNUE (768 → 32x2 → 16 → 16 → 1). It is trained only on games the engine played
  against itself, generation after generation; this version uses the network trained on the data of
  generations 2 to 10 ("Gen 10-2")
- The network is embedded in the released exe and not part of the repository. UCI option `EvalFile`: `<embedded>`
  (default), `<material>` (no network) or a network file
- The piece-square tables are gone: without a network the evaluation is material only
- Integer evaluation: int16 for the accumulator, int8 for the other layers
- One exe for SSE4.1 and AVX2 processors: the wider registers are used if the processor has them
- Null move reduction grows with the depth and with the evaluation:
  R = 3 + depth / 4 + min((static evaluation − beta) / 200, 3)
- No null move if the transposition table already says that the node is below beta
- New name; versions have three digits
- Bench: 19385 without a network, 22674 with the embedded one (008: 27059)

#### Tests

Not played against 008 directly; each step was tested on its own. Time control 10 s + 0.1 s,
Karpov.pgn openings. Elo errors: 95 %.

| Test | Games | W – L – D | Score | Elo |
|---|---|---|---|---|
| Network Gen 10-2 (float code) vs Ynode 0102 (CCRL Blitz 2854) | 400 | 230 – 74 – 96 | 69.5 % | +143 −30 +33 |
| int16 / int8 vs float code, same network | 488 | 139 – 98 – 251 | 54.2 % | +29 −21 +22 |
| Null move changes vs the version before them | 338 | 81 – 64 – 193 | 52.5 % | +17 −24 +24 |

The last two matches were stopped before their planned end (600 and 400 games). The gain of the null move
changes is likely, but within the error margin. Time forfeits: one in the second match (float code), none in the third.

---
### 008

Finer late move reductions, and the tools to train the engine's own NNUE (off by default).

#### Changes
- Late move reductions by history: a quiet move with good history is reduced less, one with bad
  history more (one ply per 8192 points of from-to history + both continuation histories)
- "Improving": the static evaluation is compared with the one two plies earlier; if it has not
  risen, late quiet moves are reduced one ply more
- Late captures and promotions that lose material (SEE < 0) and do not give check are reduced too:
  half the table value, at least one ply
- Killers and the counter move are still not reduced
- Fix: a clock at 0 or below was taken for "no clock" and searched without a limit;
  the engine now moves at once
- UCI option `MoveOverhead` (ms, default 30)
- Own NNUE, generation 0 (experimental): self-play data (`datagen`), data filter, trainer and gradient
  check, network 768 → 32 → 16 → 16 → 1 evaluated with SSE2. No network is included: without the UCI option
  `EvalFile` the hand-made evaluation is used, as in 007. Design: docs/NNUE.md
- Bench: 27059 (007: 29328)

#### Test vs 007

| | |
|---|---|
| Games | 1864 |
| Result (W – L – D) | 620 – 522 – 722 |
| Score | 52.6 % |
| Elo | +18 ± 12 |
| Time forfeits | none |
| Time control | 10 s + 0.1 s, Hash 32 MB, Karpov.pgn openings |
| SPRT | not used; match stopped at 1864 games with a clear lead |

The opponent was the 007 search with the clock fix. Before that, each change was tested alone
against it over 600 games (± 22 each): losing captures +17, history +14, improving +13.

---
### 007

Move ordering learned from the search (history bonus / penalty, counter moves, continuation history),
full principal variation search and the transposition table in quiescence.

#### Changes
- History split into its own classes, all held by `History`: `Killers`, `QuietHistory`,
  `CounterMoves`, `ContinuationHistory`
- Quiet history: the quiet move that causes a beta cutoff gets a bonus, the quiet moves searched before
  it in the same node get a penalty; "gravity" update keeps every score within ±16384
  (amount per cutoff: min(16·d² + 32·d + 16, 1200))
- Search stack: the move played at every ply of the current path (two entries before the root)
- Counter moves: the quiet move that last refuted the opponent's previous move
  ([piece][to square] of that move), tried right after the killers, not reduced by LMR
- Continuation history: how well a quiet move answered the move one ply earlier and two plies
  earlier ([previous piece][previous to][piece][to]); quiet move score = from-to history + both
- Killers of the next ply are cleared on entering a node
- Principal variation search: the first move with the full window, every later move with a zero window
  (reduced if LMR applies), searched again only if it beats alpha
- Quiescence uses the transposition table: cutoffs by bound, TT move first, results stored with depth 0;
  a quiescence result never replaces a result of the main search
- Clean-ups: named sizes instead of bare numbers (`Color.Count`, `Piece.Count`, `Square.Count` …),
  `UndoInfo` → `UnmakeInfo`, `TTable.Probe` → `LookUp`
- Same depth with far fewer nodes: bench 10 from 3.79 million to 0.99 million nodes
- Bench: 29328 (006: 89534)

#### Test vs 006

| | |
|---|---|
| Games | 39 |
| Result (W – L – D) | 21 – 3 – 15 |
| Score | 73.1 % |
| Elo | +173 ± 91 |
| Time forfeits | none |
| Time control | 5 s + 0.5 s, Hash 32 MB, Karpov.pgn openings |
| SPRT (0, 30) | H1 accepted (bounds ±2.94) |

---

### 006

Static exchange evaluation (SEE).

#### Changes
- `SEE` class: the material result of the exchange on a move's target square, least valuable
  attacker first, x-rays included; promotions and en passant of the move itself; the king only
  captures when it cannot be taken back. Cross-checked against a brute-force exchange search on
  10 million moves (0 differences)
- Move ordering: captures and promotions that lose material (SEE < 0) are tried after the quiet moves
- Quiescence: losing captures are skipped when not in check
- SEE pruning: in a shallow node (depth <= 8, not the root, not in check, never the first move)
  a move that does not give check is skipped if its SEE is below −100 per ply (quiet moves)
  or −20 per ply² (captures)
- Captures of a piece worth at least the capturer skip the SEE computation (never < 0)
- `Pos.AttackersTo`: attackers of a square for a given occupancy
- Bench: 89534 (005: 254051)

#### Test vs 005

| | |
|---|---|
| Games | 149 |
| Result (W – L – D) | 56 – 41 – 52 |
| Score | 55.0 % |
| Elo | +35 ± 45 |
| Time forfeits | 1 (lost by 005) |
| Time control | 5 s + 0.5 s, Hash 32 MB, Karpov.pgn openings |
| SPRT (0, 15) | not decided, LLR 0.79 (bounds ±2.94); stopped at the cut-off agreed in advance |

The test machine shut down from overheating three times, so the match was run four times.
The three cut-short runs (141 games, 53 – 45 – 43) point the same way: all 290 games together
give 109 – 86 – 95, about +28 Elo.

---

### 005

Reverse futility, futility and late move pruning.

#### Changes
- Reverse futility pruning: in a shallow node (depth <= 6) far above beta
  (static eval − 80 per ply ≥ beta), return without searching
- Futility pruning: in a shallow node (depth <= 3) far below alpha
  (static eval + 100 + 100 per ply ≤ alpha), quiet moves that do not give check are skipped
- Late move pruning: in a shallow node (depth <= 3) only the first 3 + depth² quiet moves are searched
- None of them on the PV or in check; the static evaluation is computed once per node
- A stopped iteration is not thrown away: a root move searched to the end that beat
  the previous best (or failed high) is played
- Bench: 254051

#### Test vs 004

| | |
|---|---|
| Games | 55 |
| Result (W – L – D) | 29 – 7 – 19 |
| Score | 70.0 % |
| Elo | +147 ± 79 |
| Time forfeits | none |
| Time control | 5 s + 0.5 s, Hash 32 MB, Karpov.pgn openings |
| SPRT (0, 30) | H1 accepted, LLR 2.97 (bounds ±2.94) |

---

### 004

Aspiration windows and late move reductions.

#### Changes
- Aspiration windows: from depth 4, ±25 around the last score, doubled on a fail low / high,
  full window past 1000; not around mate scores
- Late move reductions (`LMR` class): logarithmic table, one ply less in PV nodes; quiet,
  non-killer moves after the first 3 (4 in PV nodes), from depth 3, not in check and not giving check;
  reduced zero-window search, full re-search if it beats alpha
- `MakeMove` takes an illegal move back itself and returns false; new `IsLegal`
- Same time, deeper search: about 2–3 plies more than 003 (startpos depth 8 → 11 in 3 s)
- Known weakness: null move in zugzwang positions (e.g. Morphy's mate in 2, 1.Ra6!) is now missed
- Bench: 304566

#### Test vs 003

| | |
|---|---|
| Games | 210 |
| Result (W – L – D) | 118 – 41 – 51 |
| Score | 68.3 % |
| Elo | +134 ± 43 |
| Time forfeits | 1 (lost by 003) |
| Time control | 5 s + 0.5 s, Hash 32 MB, Karpov.pgn openings |
| SPRT (0, 10) | H1 accepted, LLR 2.98 (bounds ±2.94) |

---

### 003

Null move pruning, staged move generation, killer moves and history heuristic.

#### Changes
- Null move pruning (R = 3, from depth 3; not in check or without pieces, not twice in a row)
- Staged move generation (`MovePicker`): TT move → PV move → captures (MVV-LVA) → killers → quiet moves by history
- TT moves and killers are checked with `IsPseudoLegal` before they are played
  (cross-checked against the move generator on 82,339 positions)
- Killer moves (two per ply) and quiet history (`History` class)
- Bench: 899762

#### Test vs 002

| | |
|---|---|
| Games | 120 |
| Result (W – L – D) | 76 – 20 – 24 |
| Score | 73.3 % |
| Elo | +176 ± 62 |
| Without time forfeits | 63 – 16 – 24, ≈ +171 Elo |
| Time control | 5 s + 0.5 s, Hash 32 MB, Karpov.pgn openings |
| SPRT (0, 10) | stopped early at LLR 1.87 (bounds ±2.94) with a clear lead |

Note: 17 games were lost on time (13 by 002, 4 by 003). Most came while other heavy
processes were running on the test machine; without them the result is about the same.

---

### 002

Transposition table and repetition detection.

#### Changes
- Transposition table (`TTable`): native memory aligned to the cache line, 1 MB – 64 GB;
  lock-free 16-byte entries ready to be shared by several threads; cutoffs by bound,
  TT move ordered first, mate scores stored relative to the node
- UCI option `Hash` (default 16 MB), cleared by `ucinewgame`
- Repetition detection: game positions plus the search path; a repeated position scores as a draw
- `PvPath`: every search call fills the best line it is given (replaces the triangular PV table)
- `bench [depth]` command: fixed positions, total node count
- Bench: 1422552

#### Test vs 001

| | |
|---|---|
| Games | 53 |
| Result (W – L – D) | 28 – 1 – 24 |
| Score | 75.5 % |
| Elo | +195 ± 69 |
| Time control | 5 s + 0.5 s, Hash 32 MB, Karpov.pgn openings |
| SPRT (0, 10) | H1 accepted, LLR 2.96 (bounds ±2.94) |

---

### 001 – Starting point

First version, the base for all later tests.

#### Contents
- Board: bitboard position with make/unmake, incremental Zobrist hash, castling and en passant, FEN in/out
- Attacks: knight / king / pawn tables, magic bitboards for sliders
- Move generation: pseudo-legal, noisy and quiet moves separately; perft verified on the standard positions
- Search: iterative deepening, alpha-beta (negamax, fail-soft), quiescence, check extension,
  fifty-move rule, mate / stalemate detection, PV move first, MVV-LVA for captures
- Time control: movetime, wtime/btime/winc/binc/movestogo, infinite, stop
- Evaluation: material (P 100, N 320, B 330, R 500, Q 900) + rule-based piece-square tables,
  blended by game phase
- UCI: uci, isready, ucinewgame, position, go, stop, quit; debug commands `d`, `perft N`

#### Test

| | |
|---|---|
| Opponent | material-only evaluation (sanity check, not an SPRT) |
| Games | 60 |
| Result (W – L – D) | 22 – 13 – 25 |
| Elo | +52 ± 68 |
| Time control | 5 s + 0.05 s |
