#!/usr/bin/env python3
"""
Conway's Game of Life — JAX
============================
RISC-V Mentorship Coding Challenge

ITERATION
  lax.reduce_window slides a 3×3 kernel over every cell simultaneously —
  one fused XLA op replaces the classic nested for-loop over neighbours.
  lax.scan drives N generations as a single compiled graph, never leaving XLA.

RECURSION
  step() is a pure function: universe(T+1) = step(universe(T)).
  The Gosper Glider Gun makes this structural recursion visible — it fires a
  new glider every 30 generations indefinitely, a period-30 oscillator that
  proves unbounded growth is possible from a finite seed.

JAX TRANSFORMS
  @jax.jit          compile step() to XLA once; every subsequent call is
                    native-speed with zero Python interpreter overhead.
  lax.reduce_window vectorised sliding-window sum across the full grid.
  lax.scan          functional fold: threads grid state through N steps
                    as one unrolled XLA program.
"""

import os
import sys
import time
import select
import termios
import tty
import signal
import warnings
import logging
import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import jax                
import jax.numpy as jnp  
import jax.lax as lax    



@jax.jit
def step(grid: jnp.ndarray) -> jnp.ndarray:
    """
    One Conway generation — fully vectorised, zero Python loops.

    reduce_window computes the 8-neighbour sum by summing a 3×3 window
    then subtracting the centre cell.  The four rules collapse into two
    boolean expressions that JAX evaluates element-wise across the entire
    grid in a single XLA kernel dispatch.
    """
    nbrs    = lax.reduce_window(grid, 0, lax.add, (3, 3), (1, 1), "SAME") - grid
    survive = grid      * ((nbrs == 2) | (nbrs == 3))  
    born    = (1 - grid) * (nbrs == 3)                 
    return (survive | born).astype(jnp.int32)


def run_n_steps(grid: jnp.ndarray, n: int) -> jnp.ndarray:
    """Advance n generations inside XLA — lax.scan builds the loop as a
    single fused program so Python is not re-entered per step."""
    final, _ = lax.scan(lambda g, _: (step(g), None), grid, None, length=n)
    return final


def make_grid_random(rows: int, cols: int, density: float = 0.28) -> jnp.ndarray:
    """Uniformly random soup.  Uses a fresh seed each call so every reset
    produces a genuinely different universe."""
    return jnp.array(
        (np.random.default_rng(None).random((rows, cols)) < density).astype(np.int32)
    )


# Gosper Glider Gun cell coordinates (discovered 1970, MIT).
_GUN_ROWS = np.array([
    5,5,6,6, 5,6,7,4,3,3,8,9,9, 6,4,8,5,6,7,6,
    3,4,5,3,4,5,2,6, 1,2,6,7, 3,4,3,4
], dtype=np.int32)
_GUN_COLS = np.array([
    1,2,1,2, 11,11,11,12,13,14,12,13,14, 15,16,16,17,17,17,18,
    21,21,21,22,22,22,23,23, 25,25,25,25, 35,35,36,36
], dtype=np.int32)


def make_grid_glider_gun(rows: int, cols: int) -> jnp.ndarray:
    """
    Gosper Glider Gun — the first known pattern with unbounded population growth.
    The gun is the canonical demonstration of RECURSION in Life: the same
    34-cell structure repeats its firing cycle forever.
    """
    g    = np.zeros((rows, cols), dtype=np.int32)
    mask = (_GUN_ROWS < rows) & (_GUN_COLS < cols)   
    g[_GUN_ROWS[mask], _GUN_COLS[mask]] = 1         
    return jnp.array(g)


_RAMP = [
    "\033[38;5;23m",   "\033[38;5;29m",   "\033[38;5;35m",   "\033[38;5;41m",
    "\033[38;5;83m",   "\033[38;5;119m",  "\033[38;5;154m",  "\033[38;5;190m",
    "\033[38;5;226m",  "\033[38;5;220m",  "\033[38;5;214m",  "\033[38;5;208m",
    "\033[38;5;202m",  "\033[38;5;196m",  "\033[38;5;161m",  "\033[38;5;201m",
]  # teal → green → lime → yellow → amber → orange → red → magenta

_RST     = "\033[0m"
_HOME    = "\033[H"
_HIDE    = "\033[?25l"
_SHOW    = "\033[?25h"
_ALT_ON  = "\033[?1049h"
_ALT_OFF = "\033[?1049l"
_BG      = "\033[40m"
_LIVE    = "\u2588"   
_DEAD    = " "


def _build_frame(
    grid_np: np.ndarray,
    age_np: np.ndarray,
    rows: int,
    cols: int,
    gen: int,
    paused: bool,
) -> str:
    parts = [_HOME, _BG]

    for r in range(rows - 1):   
        row = []
        gr  = grid_np[r]
        ar  = age_np[r]
        for c in range(cols):
            if gr[c]:
                row.append(_RAMP[min(int(ar[c]), len(_RAMP) - 1)])
                row.append(_LIVE)
            else:
                row.append(_BG)
                row.append(_DEAD)
        row.append(_RST)
        parts.append("".join(row))

    state  = "PAUSED" if paused else "live"
    keys   = "spc:pause  r:random  g:gun  +/-:speed  q:quit"
    status = f"\033[38;5;240m  gen {gen:>7}  {state}  {keys}\033[0m"
    parts.append(f"\033[{rows};1H{status}\033[K")

    return "".join(parts)



def _term_size(default: tuple = (36, 100)) -> tuple:
    try:
        sz = os.get_terminal_size()
        return sz.lines, sz.columns
    except OSError:
        return default


def _raw(fd: int):
    old = termios.tcgetattr(fd)
    tty.setraw(fd)
    return old


def _key() -> str | None:
    return sys.stdin.read(1) if select.select([sys.stdin], [], [], 0)[0] else None


def _handle_key(key, grid, age, gen, paused, delay, rows, cols):
    quit_req = False
    if key == "q":
        quit_req = True
    elif key == " ":
        paused = not paused
    elif key == "r":
        grid = make_grid_random(rows, cols)
        age  = jnp.zeros((rows, cols), dtype=jnp.int32)
        gen  = 0
    elif key == "g":
        grid = make_grid_glider_gun(rows, cols)
        age  = jnp.zeros((rows, cols), dtype=jnp.int32)
        gen  = 0
    elif key == "+":
        delay = max(0.01, delay - 0.01)
    elif key == "-":
        delay = min(2.0, delay + 0.02)
    return grid, age, gen, paused, delay, quit_req


def main():
    rows, cols = _term_size()

    grid   = make_grid_random(rows, cols)
    age    = jnp.zeros((rows, cols), dtype=jnp.int32)
    gen    = 0
    paused = False
    delay  = 0.07

    sys.stderr.write("warming up JAX... ")
    sys.stderr.flush()
    step(grid).block_until_ready()
    sys.stderr.write("ok\n")
    sys.stderr.flush()

    sys.stdout.write(_ALT_ON + _HIDE + _BG)
    sys.stdout.flush()

    fd  = sys.stdin.fileno()
    old = _raw(fd)

    def _restore(_s=None, _f=None):
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write(_SHOW + _ALT_OFF + _RST + "\n")
        sys.stdout.flush()

    signal.signal(signal.SIGINT,  _restore)
    signal.signal(signal.SIGTERM, _restore)

    grid_np = np.array(grid)
    age_np  = np.array(age)

    try:
        while True:
            t0  = time.perf_counter()
            key = _key()

            grid, age, gen, paused, delay, quit_req = _handle_key(
                key, grid, age, gen, paused, delay, rows, cols
            )
            if quit_req:
                break

            if not paused:
                nxt     = step(grid)
                age     = jnp.where(nxt == 1, jnp.where(grid == 1, age + 1, 1), 0)
                grid    = nxt
                gen    += 1
                grid_np = np.array(grid)
                age_np  = np.array(age)

            sys.stdout.write(_build_frame(grid_np, age_np, rows, cols, gen, paused))
            sys.stdout.flush()

            if (wait := delay - (time.perf_counter() - t0)) > 0:
                time.sleep(wait)

    finally:
        _restore()
        sys.stdout.write("done.\n")


if __name__ == "__main__":
    main()
