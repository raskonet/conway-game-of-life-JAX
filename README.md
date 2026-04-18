# Conway's Game of Life — JAX

RISC-V Mentorship Coding Challenge submission.

Conway's Game of Life is a cellular automaton on an infinite 2D grid. Every cell is either alive or dead. At each generation, four rules are applied simultaneously to every cell:

1. A live cell with fewer than 2 live neighbours dies (underpopulation)
2. A live cell with 2 or 3 live neighbours survives
3. A live cell with more than 3 live neighbours dies (overpopulation)
4. A dead cell with exactly 3 live neighbours becomes alive (reproduction)

No further input is needed after the initial state — the entire future of the universe is determined by these four rules.

## Implementation

The simulation is written in Python using [JAX](https://github.com/jax-ml/jax), Google's library for high-performance numerical computing. JAX compiles Python functions to [XLA](https://openxla.org/xla) (Accelerated Linear Algebra), producing native-speed code that runs identically on CPU, GPU, and TPU without code changes.

### Iteration

The classic implementation of Conway's rules requires iterating over every cell and counting its 8 neighbours — an O(rows × cols) double for-loop per generation. This implementation replaces that entirely with `jax.lax.reduce_window`, which slides a 3×3 summation kernel over the grid in a single vectorised XLA kernel dispatch. The four rules then collapse into two element-wise boolean expressions applied across the full grid simultaneously.

```python
@jax.jit
def step(grid):
    nbrs    = lax.reduce_window(grid, 0, lax.add, (3, 3), (1, 1), "SAME") - grid
    survive = grid       * ((nbrs == 2) | (nbrs == 3))
    born    = (1 - grid) * (nbrs == 3)
    return (survive | born).astype(jnp.int32)
```

Multi-step simulation uses `jax.lax.scan`, which unrolls N generations as a single fused XLA program — the Python interpreter is not re-entered between steps.

### Recursion

`step()` is a pure function: `universe(T+1) = step(universe(T))`. The universe at any future generation is computed by applying this function recursively. The Gosper Glider Gun makes structural recursion visible in the simulation itself — it is a period-30 oscillator that emits a new glider every 30 generations indefinitely, a self-reproducing structure that proves unbounded population growth is possible from a finite seed.

### Convergence

Life on a finite grid always eventually enters a cycle. Random soup (~28% density) typically converges within a few hundred generations into a sparse field of still lifes and period-2 blinkers — its limit cycle has period 2 and is essentially static. The Glider Gun takes far longer to settle and produces a richer limit cycle, demonstrating that the convergence timescale is highly sensitive to the initial condition.

## Running

```bash
pip install -r requirements.txt
python main.py
```

Requires a 256-colour terminal. Tested on Linux with gnome-terminal and xterm.

| Key | Action |
|-----|--------|
| `space` | pause / resume |
| `r` | new random universe |
| `g` | Gosper Glider Gun |
| `+` / `-` | increase / decrease speed |
| `q` | quit |

## Files

```
main.py           simulation and renderer
test_conway.py    functional verification suite (44 tests)
run_static.py     analysis runner (pyflakes, ruff, mypy)
requirements.txt  Python dependencies
```

## Tests

```bash
pip install pytest
python -m pytest test_conway.py -v
```

The suite covers known Life patterns (still lifes, oscillators, the glider spaceship), all four Conway rules at their boundary conditions, JAX-specific invariants (dtype stability, determinism, `lax.scan` correctness), and Python-heap memory growth via `tracemalloc`.
