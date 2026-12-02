# Nonogram Solver

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![make.fun](https://img.shields.io/badge/built%20for-make.fun-8A2BE2)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Node 22](https://img.shields.io/badge/Node-22-green)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram (paint-by-numbers) solver written for the
[make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
($150 USDC, 50 places paid).

## How it works

`main.ts` (Node 22, stdlib only, no dependencies) reads the 10 puzzles
from `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
for each one, in a single run:

- **Exact line solving.** For every row and column, a forward/backward
  dynamic program over the block placements finds the cells that take
  the same value in *every* placement consistent with the cells already
  known. Forced cells are filled in; a line with no consistent
  placement is a contradiction. No placement enumeration is used here.
- **Propagation.** Line solving repeats over all rows and columns
  until a fixed point (or a contradiction), driven by dirty-line
  tracking so only lines affected by a new assignment are re-solved.
- **Probing.** Unknown cells are tried both ways (most constrained
  lines first, deterministic order); if one value contradicts, the
  cell is fixed to the other value. Probing repeats until no progress.
- **Backtracking search.** When probing stalls, the solver branches on
  the line with the fewest consistent placements (counted with a
  capped counting DP) and tries its placements one by one, or falls
  back to single-cell branching when the placement count is large.
  Every search node propagates before branching.

All budgets are counted in work (propagations, probe steps, search
nodes), never in wall time, so two executions produce byte-identical
output. No clock and no randomness are used anywhere.

## Practice results

On the kit's practice set the solver answers 6 of 10 puzzles
(i001–i006) in about 12 seconds on this machine, for a practice
score of 6,000 / 10,000 — above the house baseline line-guess 1.0.0,
which scores 2,000 / 10,000 on the same set.

## Layout

- `main.ts` — the whole solver, run as `node /bot/main.ts`
- `.makefun/owner.json` — payout wallet for the bounty
- `LICENSE` — MIT

## License

MIT — see [LICENSE](LICENSE).
