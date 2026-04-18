"""
Functional Verification Suite — conway_jax.py
==============================================
Covers:
  1. Known-pattern correctness  (still lifes, oscillators, spaceships)
  2. Rule boundary conditions   (underpopulation, overcrowding, birth, survival)
  3. Edge cases                 (empty grid, full grid, single cell, borders)
  4. JAX-specific invariants    (dtype stability, shape stability, determinism)
  5. lax.scan multi-step        (round-trip oscillators, population monotonics)
  6. Age array semantics
  7. Grid factory functions
  8. Memory growth              (tracemalloc — Python-level ASAN equivalent)
"""

import sys, types, unittest, gc, tracemalloc
import numpy as np
import jax
import jax.numpy as jnp

import importlib, types as _types

def _load_module(path):
    spec   = importlib.util.spec_from_file_location("conway_jax", path)
    mod    = importlib.util.module_from_spec(spec)
    import unittest.mock as mock
    with mock.patch("builtins.print"), \
         mock.patch("sys.stdout"), \
         mock.patch("time.sleep"):
        spec.loader.exec_module(mod)
    return mod

cx = _load_module("/home/claude/conway_jax.py")
step        = cx.step
run_n_steps = cx.run_n_steps



def g(arr):
    return jnp.array(arr, dtype=jnp.int32)

def pad_pattern(pattern, rows=10, cols=10, origin=(1,1)):
    grid = np.zeros((rows, cols), dtype=np.int32)
    r0, c0 = origin
    p = np.array(pattern, dtype=np.int32)
    grid[r0:r0+p.shape[0], c0:c0+p.shape[1]] = p
    return jnp.array(grid)


class TestStillLifes(unittest.TestCase):
    """Still lifes must be identical after one step."""

    BLOCK = [[1,1],[1,1]]

    BEEHIVE = [
        [0,1,1,0],
        [1,0,0,1],
        [0,1,1,0],
    ]

    LOAF = [
        [0,1,1,0],
        [1,0,0,1],
        [0,1,0,1],
        [0,0,1,0],
    ]

    BOAT = [
        [1,1,0],
        [1,0,1],
        [0,1,0],
    ]

    def _assert_still(self, pattern, name):
        grid  = pad_pattern(pattern, rows=12, cols=12, origin=(2,2))
        after = step(grid)
        self.assertTrue(
            jnp.array_equal(grid, after),
            f"Still life '{name}' changed after one step.\n"
            f"Before:\n{np.array(grid)}\nAfter:\n{np.array(after)}"
        )

    def test_block(self):     self._assert_still(self.BLOCK,   "Block")
    def test_beehive(self):   self._assert_still(self.BEEHIVE, "Beehive")
    def test_loaf(self):      self._assert_still(self.LOAF,    "Loaf")
    def test_boat(self):      self._assert_still(self.BOAT,    "Boat")


class TestOscillators(unittest.TestCase):

    def test_blinker_period_2(self):
        """Vertical blinker → horizontal → vertical (period 2)."""
        vert = pad_pattern([[1],[1],[1]], rows=7, cols=7, origin=(2,3))
        horiz= pad_pattern([[1,1,1]],    rows=7, cols=7, origin=(3,2))

        gen1 = step(vert)
        gen2 = step(gen1)

        self.assertTrue(jnp.array_equal(gen1, horiz), "Blinker gen1 should be horizontal")
        self.assertTrue(jnp.array_equal(gen2, vert),  "Blinker gen2 should restore vertical")

    def test_blinker_via_scan(self):
        """lax.scan over even steps must return to original."""
        vert = pad_pattern([[1],[1],[1]], rows=7, cols=7, origin=(2,3))
        for n in [2, 4, 10, 100]:
            with self.subTest(n=n):
                result = run_n_steps(vert, n)
                self.assertTrue(
                    jnp.array_equal(vert, result),
                    f"Blinker after {n} steps should equal original"
                )

    def test_toad_period_2(self):
        """Toad oscillator — period 2."""
        p1 = pad_pattern([
            [0,1,1,1],
            [1,1,1,0],
        ], rows=8, cols=10, origin=(3,3))
        p2 = pad_pattern([
            [0,0,1,0],
            [1,0,0,1],
            [1,0,0,1],
            [0,1,0,0],
        ], rows=8, cols=10, origin=(2,3))

        self.assertTrue(jnp.array_equal(step(p1), p2), "Toad gen1 mismatch")
        self.assertTrue(jnp.array_equal(step(p2), p1), "Toad gen2 mismatch")

    def test_beacon_period_2(self):
        """Beacon oscillator — period 2."""
        p1 = pad_pattern([
            [1,1,0,0],
            [1,1,0,0],
            [0,0,1,1],
            [0,0,1,1],
        ], rows=10, cols=10, origin=(3,3))
        p2 = pad_pattern([
            [1,1,0,0],
            [1,0,0,0],
            [0,0,0,1],
            [0,0,1,1],
        ], rows=10, cols=10, origin=(3,3))

        self.assertTrue(jnp.array_equal(step(p1), p2), "Beacon gen1 mismatch")
        self.assertTrue(jnp.array_equal(step(p2), p1), "Beacon gen2 mismatch")



class TestConwayRules(unittest.TestCase):

    def _centre_after(self, n_neighbours, alive):
        """Place centre_alive at [5,5] with n_neighbours around it, advance one step."""
        grid = np.zeros((11, 11), dtype=np.int32)
        grid[5, 5] = int(alive)
        positions = [(4,4),(4,5),(4,6),(5,4),(5,6),(6,4),(6,5),(6,6)]
        for i in range(n_neighbours):
            r, c = positions[i]
            grid[r, c] = 1
        result = step(jnp.array(grid))
        return int(np.array(result)[5, 5])

    def test_rule1_underpop_0(self):
        self.assertEqual(self._centre_after(0, alive=True), 0, "Live cell, 0 nbrs → should die")
    def test_rule1_underpop_1(self):
        self.assertEqual(self._centre_after(1, alive=True), 0, "Live cell, 1 nbr  → should die")

    def test_rule2_survive_2(self):
        self.assertEqual(self._centre_after(2, alive=True), 1, "Live cell, 2 nbrs → should survive")
    def test_rule2_survive_3(self):
        self.assertEqual(self._centre_after(3, alive=True), 1, "Live cell, 3 nbrs → should survive")

    def test_rule3_overpop_4(self):
        self.assertEqual(self._centre_after(4, alive=True), 0, "Live cell, 4 nbrs → should die")
    def test_rule3_overpop_5(self):
        self.assertEqual(self._centre_after(5, alive=True), 0, "Live cell, 5 nbrs → should die")
    def test_rule3_overpop_8(self):
        self.assertEqual(self._centre_after(8, alive=True), 0, "Live cell, 8 nbrs → should die")

    def test_rule4_birth_3(self):
        self.assertEqual(self._centre_after(3, alive=False), 1, "Dead cell, 3 nbrs → should be born")
    def test_rule4_no_birth_2(self):
        self.assertEqual(self._centre_after(2, alive=False), 0, "Dead cell, 2 nbrs → should stay dead")
    def test_rule4_no_birth_4(self):
        self.assertEqual(self._centre_after(4, alive=False), 0, "Dead cell, 4 nbrs → should stay dead")


class TestEdgeCases(unittest.TestCase):

    def test_empty_grid_stays_empty(self):
        grid = jnp.zeros((20, 20), dtype=jnp.int32)
        self.assertTrue(jnp.array_equal(step(grid), grid), "Empty grid should stay empty")

    def test_single_cell_dies(self):
        grid = jnp.zeros((10, 10), dtype=jnp.int32).at[5,5].set(1)
        after = step(grid)
        self.assertEqual(int(after.sum()), 0, "Single isolated cell must die")

    def test_two_cells_die(self):
        grid = jnp.zeros((10, 10), dtype=jnp.int32).at[5,5].set(1).at[5,6].set(1)
        after = step(grid)
        self.assertEqual(int(after.sum()), 0, "Two adjacent cells must die")

    def test_full_grid_shrinks(self):
        """Full grid: every cell has 8 neighbours → all die except border effects."""
        grid = jnp.ones((10, 10), dtype=jnp.int32)
        after = step(grid)
        self.assertLess(int(after.sum()), int(grid.sum()), "Full grid population should decrease")

    def test_minimal_1x1(self):
        """1×1 grid — should not crash and cell should die."""
        grid  = jnp.array([[1]], dtype=jnp.int32)
        after = step(grid)
        self.assertEqual(after.shape, (1, 1))
        self.assertEqual(int(after[0,0]), 0)

    def test_non_square_grid(self):
        grid = jnp.zeros((5, 20), dtype=jnp.int32)
        after = step(grid)
        self.assertEqual(after.shape, (5, 20))

    def test_large_grid_no_crash(self):
        grid = cx.make_grid_random(100, 100)
        after = step(grid)
        self.assertEqual(after.shape, (100, 100))



class TestJAXInvariants(unittest.TestCase):

    def test_output_dtype_int32(self):
        grid = cx.make_grid_random(20, 20)
        after = step(grid)
        self.assertEqual(after.dtype, jnp.int32, "step() must return int32")

    def test_output_shape_preserved(self):
        for shape in [(10,10), (5,30), (50,50)]:
            with self.subTest(shape=shape):
                grid  = jnp.zeros(shape, dtype=jnp.int32)
                after = step(grid)
                self.assertEqual(after.shape, shape)

    def test_values_binary(self):
        """All output values must be 0 or 1."""
        grid  = cx.make_grid_random(30, 30)
        after = step(grid)
        vals  = np.array(after)
        self.assertTrue(
            np.all((vals == 0) | (vals == 1)),
            f"Non-binary values found: {np.unique(vals)}"
        )

    def test_determinism(self):
        """Same input must produce same output on every call."""
        grid = cx.make_grid_random(30, 30)
        r1   = np.array(step(grid))
        r2   = np.array(step(grid))
        np.testing.assert_array_equal(r1, r2, "step() is non-deterministic")

    def test_no_negative_values(self):
        grid  = cx.make_grid_random(20, 20)
        after = step(grid)
        self.assertTrue(int(after.min()) >= 0, "Negative cell values detected")

    def test_scan_matches_sequential(self):
        """run_n_steps(grid, n) must equal applying step() n times manually."""
        grid = cx.make_grid_random(15, 15)
        n    = 7
        manual = grid
        for _ in range(n):
            manual = step(manual)
        scanned = run_n_steps(grid, n)
        np.testing.assert_array_equal(
            np.array(manual), np.array(scanned),
            "lax.scan result diverges from sequential step()"
        )

    def test_scan_zero_steps(self):
        """run_n_steps(grid, 0) should return the original grid unchanged."""
        grid   = cx.make_grid_random(10, 10)
        result = run_n_steps(grid, 0)
        np.testing.assert_array_equal(np.array(grid), np.array(result))

    def test_population_conservation_still_life(self):
        """Block (still life) must conserve population exactly."""
        grid = pad_pattern([[1,1],[1,1]], rows=10, cols=10, origin=(4,4))
        pop_before = int(grid.sum())
        pop_after  = int(step(grid).sum())
        self.assertEqual(pop_before, pop_after, "Block population must not change")



class TestGlider(unittest.TestCase):
    """
    A glider travels diagonally: after 4 steps it reproduces itself
    shifted by (+1, +1).  We verify population is conserved over 4 steps.
    """
    GLIDER = [
        [0,1,0],
        [0,0,1],
        [1,1,1],
    ]

    def test_glider_population_preserved(self):
        grid = pad_pattern(self.GLIDER, rows=20, cols=20, origin=(2,2))
        pop0 = int(grid.sum())
        for _ in range(4):
            grid = step(grid)
        pop4 = int(grid.sum())
        self.assertEqual(pop0, pop4, "Glider must preserve population over 4 steps")

    def test_glider_translates(self):
        """After 4 steps the glider should have moved — grids must differ."""
        g0 = pad_pattern(self.GLIDER, rows=20, cols=20, origin=(2,2))
        g4 = run_n_steps(g0, 4)
        self.assertFalse(
            jnp.array_equal(g0, g4),
            "Glider at step 0 and step 4 should not be equal (it moved)"
        )



class TestFactories(unittest.TestCase):

    def test_random_shape(self):
        g = cx.make_grid_random(25, 40)
        self.assertEqual(g.shape, (25, 40))

    def test_random_binary(self):
        g  = cx.make_grid_random(20, 20)
        vals = np.array(g)
        self.assertTrue(np.all((vals == 0) | (vals == 1)))

    def test_random_density(self):
        """At density=0.3 expect roughly 20%–40% live cells."""
        g    = cx.make_grid_random(100, 100, density=0.30)
        frac = float(g.sum()) / (100*100)
        self.assertGreater(frac, 0.20)
        self.assertLess(frac, 0.45)

    def test_glider_gun_shape(self):
        g = cx.make_grid_glider_gun(40, 60)
        self.assertEqual(g.shape, (40, 60))

    def test_glider_gun_binary(self):
        g = cx.make_grid_glider_gun(40, 60)
        vals = np.array(g)
        self.assertTrue(np.all((vals == 0) | (vals == 1)))

    def test_glider_gun_has_live_cells(self):
        g = cx.make_grid_glider_gun(40, 60)
        self.assertGreater(int(g.sum()), 0)



class TestMemory(unittest.TestCase):
    def test_step_no_python_heap_growth(self):
        """
        Call step() 50 times.  Python-heap growth between the first 5
        (warm-up / JIT trace) and the next 45 should be < 1 MB.
        """
        grid = cx.make_grid_random(50, 50)

        for _ in range(5):
            grid = step(grid)
        gc.collect()

        tracemalloc.start()
        snap1 = tracemalloc.take_snapshot()

        for _ in range(50):
            grid = step(grid)

        snap2    = tracemalloc.take_snapshot()
        tracemalloc.stop()

        stats   = snap2.compare_to(snap1, "lineno")
        net_kib = sum(s.size_diff for s in stats) / 1024
        self.assertLess(
            net_kib, 1024,
            f"Python heap grew by {net_kib:.1f} KiB over 50 step() calls (limit 1 MiB)"
        )

    def test_scan_no_python_heap_growth(self):
        """run_n_steps() should not accumulate Python objects per call."""
        grid = cx.make_grid_random(30, 30)
        run_n_steps(grid, 10)   
        gc.collect()

        tracemalloc.start()
        snap1 = tracemalloc.take_snapshot()

        for _ in range(20):
            run_n_steps(grid, 50)

        snap2    = tracemalloc.take_snapshot()
        tracemalloc.stop()

        stats   = snap2.compare_to(snap1, "lineno")
        net_kib = sum(s.size_diff for s in stats) / 1024
        self.assertLess(
            net_kib, 1024,
            f"Python heap grew by {net_kib:.1f} KiB over 20 × run_n_steps(50) calls"
        )

    def test_no_unbounded_object_accumulation(self):
        """Count live Python objects before and after 100 step() calls."""
        import gc
        grid = cx.make_grid_random(20, 20)
        for _ in range(5): grid = step(grid)  
        gc.collect()

        before = len(gc.get_objects())
        for _ in range(100):
            grid = step(grid)
        gc.collect()
        after = len(gc.get_objects())

        growth = after - before
        self.assertLess(
            growth, 500,
            f"Object count grew by {growth} over 100 step() calls (limit 500)"
        )


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
