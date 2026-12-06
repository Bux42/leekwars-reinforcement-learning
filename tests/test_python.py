import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from leekrl import EPISODE_FIELDS, TRIMS, WAIT, VecEnv, load_known_builds
    from leekrl.vec import take


def play(steps, seed=1, **options):
    """Play random legal actions. Returns what was seen at each step."""
    random = np.random.default_rng(0)
    seen = []
    with VecEnv(16, seed=seed, dense_map=True, **options) as env:
        env.reset()
        for _ in range(steps):
            legal = env.legal()
            actions = np.array([random.choice(np.flatnonzero(row)) for row in legal])
            seen.append((env.floats.copy(), env.map.copy(), env.legal_actions.copy(),
                         env.legal_counts.copy(), env.held.copy(), env.held_counts.copy(),
                         env.place.copy(), env.symmetry.copy(),
                         env.rewards.copy(), env.team.copy(), env.done.copy(),
                         env.episode.copy()))
            env.step(actions)
    return seen


@unittest.skipIf(np is None, "numpy is not installed")
class PythonTests(unittest.TestCase):
    def test_shapes_and_values(self):
        with VecEnv(4, threads=2) as env:
            self.assertIsNone(env.map)
        with VecEnv(4, threads=2, dense_map=True) as env:
            env.reset()
            self.assertEqual((env.actions, env.float_count), (10566 + 37, 2705))
            self.assertEqual(env.map.shape, (4, 2381))
            self.assertEqual(len(env.legal_actions), env.legal_counts.sum())
            # Both forms of the map agree.
            at = 0
            for i, n in enumerate(env.held_counts):
                held = env.held[at:at + n]
                at += n
                np.testing.assert_array_equal(np.sort(held // 6), np.flatnonzero(env.map[i] > 1))
                np.testing.assert_array_equal(env.map[i][held // 6], held % 6 + 2)
            rows = np.array([3, 0])
            legal, counts = take(env.legal_actions, env.legal_counts, rows)
            expected = [np.flatnonzero(env.legal()[r]) for r in rows]
            np.testing.assert_array_equal(legal, np.concatenate(expected))
            self.assertEqual(counts.tolist(), [len(e) for e in expected])
            self.assertTrue((env.map[:, 1190] == 3).all())
            self.assertTrue(env.legal()[:, 0].all())
            self.assertTrue(env.first.all() and not env.done.any())
            self.assertEqual(env.legal().shape, (4, 10566 + 37))
            self.assertEqual(len(env.data_hash), 64)
            # Ending every turn leads to draws after 64 turns.
            for _ in range(200):
                env.step(np.zeros(4, np.int64))
                if env.done.all():
                    break
            self.assertTrue(env.done.any())
            winner = env.episode[env.done == 1, EPISODE_FIELDS.index("winner")]
            self.assertTrue((winner == -1).all())

    def test_deterministic(self):
        first = play(60, threads=1)
        for a, b in zip(first, play(60, threads=8)):
            for x, y in zip(a, b):
                self.assertEqual(x.tobytes(), y.tobytes())
        other = play(60, seed=2)
        self.assertFalse(np.array_equal(first[-1][0], other[-1][0]))

    def test_random_builds(self):
        from leekrl import show_builds
        from leekrl.builds import describe, random_builds
        builds = random_builds(200, seed=7)
        described = [describe(b) for b in builds]
        self.assertEqual(described, [describe(b) for b in random_builds(200, seed=7)])
        self.assertNotEqual(described, [describe(b) for b in random_builds(200, seed=8)])
        # Legal, as far as the environment is concerned.
        known = [(str(i), 1, b) for i, b in enumerate(builds)]
        with VecEnv(1, known_builds=known):
            pass
        for build in described:
            self.assertEqual((len(build["components"]), len(build["weapons"])), (8, 4))
            self.assertLessEqual(len(build["chips"]), max(0, build["stats"]["ram"]))
        # Semi-random ones too, half of them by default.
        from leekrl.builds import drawn_builds
        drawn = drawn_builds(200, seed=7)
        self.assertEqual({source for source, _ in drawn}, {"random", "semi-random"})
        self.assertEqual([(s, describe(b)) for s, b in drawn],
                         [(s, describe(b)) for s, b in drawn_builds(200, seed=7)])
        known = [(str(i), 1, b) for i, (_, b) in enumerate(drawn)]
        with VecEnv(1, known_builds=known):
            pass
        self.assertEqual({s for s, _ in drawn_builds(50, seed=7, semi_random=1)},
                         {"semi-random"})
        table = {"a": (5, 2, True, 100, 0), "b": (4, 1, False, 0, 50)}
        build = {"stats": {"tp": 15, "strength": 100, "magic": 0},
                 "weapons": ["a", "unknown"], "chips": ["b"]}
        # Twice a (11 TP, 1 of which to take it), and b.
        self.assertEqual(show_builds.best_turn(build, table), (450, (("a", 2), ("b", 1))))
        build["stats"]["tp"] = 5
        self.assertEqual(show_builds.best_turn(build, table), (50, (("b", 1),)))
        with tempfile.TemporaryDirectory() as folder:
            page = show_builds.write(Path(folder) / "page.html", show_builds.prepare(20))
            self.assertNotIn("/*DATA*/null", page.read_text("utf8"))

    def test_paired(self):
        """Paired environments start from the same seed: the same fight, two by two."""
        with VecEnv(4, seed=6, paired=True) as env, VecEnv(4, seed=6) as alone:
            env.reset()
            alone.reset()
            np.testing.assert_array_equal(env.floats[0], env.floats[1])
            np.testing.assert_array_equal(env.floats[2], env.floats[3])
            self.assertFalse(np.array_equal(env.floats[0], env.floats[2]))
            self.assertFalse(np.array_equal(alone.floats[0], alone.floats[1]))

    def test_equip(self):
        """Taking a weapon in hand without casting it: only when no cast is legal, and it
        ends the turn, so one switch at most."""
        from leekrl.peek import decode, item_names
        from leekrl.vec import action_table
        table, names = action_table(), item_names()
        equip = np.flatnonzero(table[:, 0] == 4)
        casts = (table[:, 0] == 2) | (table[:, 0] == 3)
        random = np.random.default_rng(5)
        checked = 0
        with VecEnv(32, seed=4, known_probability=0) as env:
            env.reset()
            for _ in range(400):
                legal = env.legal()
                can_cast = (legal & casts).any(1)
                self.assertFalse((legal[:, equip].any(1) & can_cast).any())
                actions = np.array([random.choice(np.flatnonzero(row)) for row in legal])
                ready = np.flatnonzero(legal[:, equip].any(1))
                for i in ready:
                    actions[i] = random.choice(equip[legal[i, equip]])
                before = env.team.copy()
                env.step(actions)
                for i in ready:
                    if env.done[i] or env.team[i] == before[i]:
                        continue                # over, or one of its summons plays
                    enemy = decode(env.floats[i], names)["leeks"][1]
                    self.assertEqual(enemy["holds"], names["weapons"][table[actions[i], 1]])
                    checked += 1
        self.assertGreater(checked, 50)

    def test_trims(self):
        """Each level leaves out more casts, and nothing else changes, but equipping: it is
        legal when no cast is."""
        from leekrl.vec import action_table
        random = np.random.default_rng(3)
        equip = action_table()[:, 0] == 4
        envs = [VecEnv(16, seed=8, skip_forced=False, trim=trim) for trim in TRIMS]
        fewer = [0, 0]
        for env in envs:
            env.reset()
        for _ in range(300):
            masks = [env.legal() for env in envs]
            for k, (more, less) in enumerate(zip(masks, masks[1:])):
                self.assertFalse((less & ~more)[:, ~equip].any())
                np.testing.assert_array_equal(less[:, :841], more[:, :841])
                fewer[k] += int((more & ~less).sum())
            actions = [random.choice(np.flatnonzero(row & ~equip)) for row in masks[-1]]
            for env in envs:
                env.step(actions)
                np.testing.assert_array_equal(env.floats, envs[0].floats)
        self.assertGreater(fewer[0], 1000)
        self.assertGreater(fewer[1], 100)
        with VecEnv(16, seed=8, skip_forced=False) as default:
            default.reset()
            envs[-1].reset()
            np.testing.assert_array_equal(default.legal(), envs[-1].legal())
        for env in envs:
            env.close()
        with self.assertRaisesRegex(ValueError, "trim must be one of"):
            VecEnv(1, trim="all")

    def test_facing(self):
        """Seen from Python: the same fights, turned."""
        from leekrl.symmetry import facing, turn, turn_back, turned_actions, turned_cells
        random = np.random.default_rng(4)
        x, y = random.integers(-30, 31, (2, 500))
        for s in range(8):
            back = turn_back(s, *turn(s, x, y))
            self.assertTrue((back[0] == x).all() and (back[1] == y).all())
        u, v = turn(facing(x, y), x, y)
        self.assertTrue(((0 <= v) & (v <= u)).all())
        actions, cells = turned_actions(), turned_cells()
        for table in (actions, cells):
            for row in table:
                self.assertEqual(len(set(row.tolist())), table.shape[1])
        options = dict(seed=6, known_builds=load_known_builds(), dense_map=True)
        rows = np.arange(32)
        with VecEnv(32, face_enemy=False, **options) as plain, VecEnv(32, **options) as env:
            plain.reset()
            env.reset()
            for _ in range(250):
                s = env.symmetry
                self.assertFalse(plain.symmetry.any())
                np.testing.assert_array_equal(env.map[rows[:, None], cells[s]], plain.map)
                legal = plain.legal()
                np.testing.assert_array_equal(env.legal()[rows[:, None], actions[s]], legal)
                chosen = np.array([random.choice(np.flatnonzero(row)) for row in legal])
                plain.step(chosen)
                env.step(actions[s, chosen])
                for name in ("rewards", "team", "first", "done", "end_rewards", "episode"):
                    np.testing.assert_array_equal(getattr(env, name), getattr(plain, name))

    def test_waiting(self):
        """An environment that waits only clears done, and others are not affected."""
        names = ("floats", "legal_counts", "held_counts", "place", "symmetry", "rewards",
                 "team", "first", "end_rewards", "episode")
        random = np.random.default_rng(1)
        with VecEnv(2, threads=2, seed=4) as env, VecEnv(2, threads=2, seed=4) as other:
            env.reset()
            other.reset()
            fights = 0
            while fights < 2:
                actions = [int(random.choice(np.flatnonzero(row))) for row in env.legal()]
                env.step(actions)
                other.step(actions)
                fights += int(env.done[0])
                kept = {name: getattr(env, name)[0].copy() for name in names}
                legal = env.legal()
                action = int(random.choice(np.flatnonzero(legal[1])))
                env.step([WAIT, action])
                self.assertEqual(env.done[0], 0)
                for name in names:
                    np.testing.assert_array_equal(getattr(env, name)[0], kept[name])
                other.step([WAIT, action])
                np.testing.assert_array_equal(env.floats, other.floats)
            with self.assertRaisesRegex(RuntimeError, "illegal action"):
                env.step([-2, 0])

    def test_sight(self):
        """Cells from which the enemy leek is seen: free cells or the actor's own, reachable,
        and the actor's own when an ordinary cast reaches the enemy leek. The fights are the
        same with or without them."""
        from leekrl.vec import action_table
        table = action_table()
        moves = {(int(dx), int(dy)) for kind, _, dx, dy in table if kind == 1}
        index, n = {}, 0
        for dy in range(-34, 35):
            for dx in range(-34, 35):
                if abs(dx) + abs(dy) <= 34:
                    index[(dx, dy)] = n
                    n += 1
        position = {i: p for p, i in index.items()}
        random = np.random.default_rng(3)
        own = seen_casts = 0
        with VecEnv(32, threads=2, seed=8, sight=True, dense_map=True) as env, \
                VecEnv(32, threads=2, seed=8) as other:
            self.assertIsNone(other.sight)
            env.reset()
            other.reset()
            for _ in range(150):
                legal = env.legal()
                starts = np.cumsum(env.sight_counts) - env.sight_counts
                for row in range(32):
                    cells = env.sight[starts[row]:starts[row] + env.sight_counts[row]]
                    self.assertEqual(len(set(cells.tolist())), len(cells))
                    for cell in cells:
                        self.assertIn(env.map[row, cell], (1, 3))        # free, or self
                        self.assertTrue(position[cell] == (0, 0) or position[cell] in moves)
                    own += 1190 in cells
                actions = [int(random.choice(np.flatnonzero(row))) for row in legal]
                env.step(actions)
                other.step(actions)
                np.testing.assert_array_equal(env.floats, other.floats)
        self.assertGreater(own, 0)

    def test_classic_ais(self):
        """Classic AIs (all of leekwars-algos-c) choose legal actions, the same ones each time,
        and beat idle."""
        from leekrl.vec import classic_ais, define_classic_ai
        def play(level, seed):
            choices, wins = [], 0
            with VecEnv(16, threads=4, seed=seed, sight=True) as env:
                env.reset()
                for _ in range(400):
                    rows = np.flatnonzero(env.team == 0)
                    actions = np.zeros(16, np.int64)            # idle: ends its turns
                    if len(rows):
                        picked = env.scripted(level, rows)
                        legal = env.legal()
                        for row, action in zip(rows, picked):
                            self.assertTrue(legal[row, action])
                        actions[rows] = picked
                        choices += picked.tolist()
                    env.step(actions)
                    over = env.done == 1
                    wins += int((env.episode[over, EPISODE_FIELDS.index("winner")] == 0).sum())
            return choices, wins
        self.assertEqual(classic_ais()[:4], ["level1", "level2", "planner", "greedy"])
        self.assertEqual(define_classic_ai("greedy{per_tp=0.5,threat=1}"),
                         "greedy{per_tp=0.5,threat=1}")
        for wrong in ("greedy{luck=1}", "level1{threat=1}", "nothing{threat=1}", "greedy{tp=}"):
            with self.assertRaises(ValueError):
                define_classic_ai(wrong)
        for level in classic_ais():
            choices, wins = play(level, 3)
            self.assertEqual(choices, play(level, 3)[0])
            self.assertGreater(wins, 0, level)
            self.assertGreater(len(set(choices)), 10, level)
        with VecEnv(2, threads=1, seed=1) as env:
            env.reset()
            with self.assertRaises(RuntimeError):
                env._check(env._lib.leekrl_vec_scripted(env._vec, 3, None, None))

    def test_branches(self):
        """Copies of fights: with the fight's own random numbers, an empty path gives the
        pending decision and a path of one action what a step gives; other paths stop or end."""
        random = np.random.default_rng(4)
        with VecEnv(8, threads=2, seed=12, sight=True) as env:
            env.reset()
            original = env.original_actions()
            rows = np.arange(8)
            zeros = np.zeros(8, np.uint64)
            for _ in range(40):
                branches = env.branch(rows, [[]] * 8, zeros)
                self.assertTrue((branches.status[:8] == 0).all())
                np.testing.assert_array_equal(branches.floats[:8], env.floats)
                for name in ("legal_actions", "held", "sight"):
                    np.testing.assert_array_equal(getattr(branches, name), getattr(env, name))
                for name in ("place", "symmetry", "team"):
                    np.testing.assert_array_equal(getattr(branches, name)[:8], getattr(env, name))
                actions = [int(random.choice(np.flatnonzero(row))) for row in env.legal()]
                paths = [[int(original[env.symmetry[i], actions[i]])] for i in rows]
                branches = env.branch(rows, paths, zeros)
                floats, status = branches.floats[:8].copy(), branches.status[:8].copy()
                winner, legal = branches.winner[:8].copy(), branches.legal_actions.copy()
                env.step(actions)
                for i in rows:
                    if env.done[i]:
                        self.assertEqual(status[i], 2)
                        self.assertEqual(winner[i], env.episode[i, EPISODE_FIELDS.index("winner")])
                    else:
                        self.assertEqual(status[i], 0)
                        np.testing.assert_array_equal(floats[i], env.floats[i])
                if not env.done.any():
                    np.testing.assert_array_equal(legal, env.legal_actions)
            # An action that is not legal stops the path where it is met.
            first = [int(original[env.symmetry[0], env.legal_actions[0]])]
            branches = env.branch([0, 0], [first + [-1], [-1]], np.array([5, 6], np.uint64))
            self.assertEqual(branches.status[1], 1)
            self.assertEqual(branches.steps[1], 0)
            self.assertIn(branches.status[0], (1, 2))
            with self.assertRaisesRegex(RuntimeError, "no such environment"):
                env.branch([9], [[]], np.zeros(1, np.uint64))

    def test_search_trees(self):
        """The trees of searches: the likeliest first, values for each team with its sign,
        growth at the end of paths, the most visited chosen."""
        import ctypes
        from leekrl.native import library
        from leekrl.search import pointer
        lib = library()
        trees = lib.leekrl_search_create()
        i32, f64, f32 = ctypes.c_int32, ctypes.c_double, ctypes.c_float
        try:
            # One tree: team 0 decides among actions 7, 8, 9.
            ok = lib.leekrl_search_start(
                trees, 1, 1.5, 0.1, pointer(np.array([0], np.int32), i32),
                pointer(np.array([0.0]), f64), pointer(np.array([3], np.int32), i32),
                pointer(np.array([7, 8, 9], np.int32), i32),
                pointer(np.array([0.2, 0.7, 0.1], np.float32), f32))
            self.assertTrue(ok)
            starts, paths = np.zeros(2, np.int32), np.zeros(64, np.int32)
            select = lambda: list(paths[:lib.leekrl_search_select(
                trees, pointer(starts, i32), pointer(paths, i32), 64)])
            def update(value, grow=0, team=0, actions=(), priors=()):
                actions = np.array(list(actions) or [0], np.int32)
                priors = np.array(list(priors) or [0], np.float32)
                self.assertTrue(lib.leekrl_search_update(
                    trees, pointer(np.array([grow], np.uint8), ctypes.c_uint8),
                    pointer(np.array([team], np.int32), i32), pointer(np.array([value]), f64),
                    pointer(np.array([len(actions) if grow else 0], np.int32), i32),
                    pointer(actions, i32), pointer(priors, f32)))
            self.assertEqual(select(), [8])                  # the likeliest
            # After 8, team 1 decides among 4 and 5, with a value of -0.5 for team 0.
            update(-0.5, grow=1, team=1, actions=(4, 5), priors=(0.9, 0.1))
            self.assertEqual(select(), [7])                  # 8 looked bad for team 0
            update(0.3)
            self.assertEqual(select(), [7])
            update(0.4)
            # Values met span -0.5 to 0.4: 7 scores 0.35 / 0.9 + 2 x 1.5 x 0.2 / 3 = 0.589,
            # 8 -0.5 / 0.9 + 2 x 1.5 x 0.7 / 2 = 0.494, 9 (0 - 0.1) / 0.9 + 2 x 0.15 = 0.189.
            self.assertEqual(select(), [7])
            update(0.0)
            actions, visits = np.zeros(8, np.int32), np.zeros(8, np.int32)
            count = lib.leekrl_search_root(trees, 0, pointer(actions, i32),
                                           pointer(visits, i32), 8)
            self.assertEqual(count, 3)
            self.assertEqual(dict(zip(actions[:3], visits[:3])), {7: 3, 8: 1, 9: 0})
            best = np.zeros(1, np.int32)
            lib.leekrl_search_best(trees, pointer(best, i32))
            self.assertEqual(best[0], 7)                      # the most visited
            self.assertEqual(lib.leekrl_search_root(trees, 1, pointer(actions, i32),
                                                    pointer(visits, i32), 8), -1)
            # Paths go on into the other team's decisions, its likeliest first.
            self.assertTrue(lib.leekrl_search_start(
                trees, 1, 1.5, 0.1, pointer(np.array([0], np.int32), i32),
                pointer(np.array([0.0]), f64), pointer(np.array([1], np.int32), i32),
                pointer(np.array([1], np.int32), i32),
                pointer(np.array([1.0], np.float32), f32)))
            self.assertEqual(select(), [1])
            update(0.5, grow=1, team=1, actions=(2, 3), priors=(0.3, 0.7))
            self.assertEqual(select(), [1, 3])
            update(0.5)
            self.assertEqual(select(), [1, 3])
        finally:
            lib.leekrl_search_destroy(trees)

    def test_item_descriptions(self):
        """Items as the game data describes them, in the order of the observation."""
        from leekrl.items import EFFECTS, STATIC, VALUES, describe_items
        from leekrl.peek import item_names
        statics, ids, values = describe_items()
        names = item_names()
        everything = names["weapons"] + names["chips"]
        self.assertEqual(statics.shape, (len(everything), STATIC))
        self.assertEqual(values.shape, (len(everything), EFFECTS, VALUES))
        flame = everything.index("flame_thrower")
        # A weapon of cost 6, range 2 to 8, with line of sight, 2 uses a turn.
        np.testing.assert_allclose(statics[flame, :7], [1, 0.6, 0.2, 0.8, 1, 0, 0.4])
        self.assertEqual(ids[flame, :3].tolist(), [1, 13, 0])            # damage, poison
        np.testing.assert_allclose(values[flame, 1, [0, 1, 4]], [0.24, 0.06, 0.2], rtol=1e-6)
        covid = everything.index("covid")
        np.testing.assert_allclose(statics[covid, [0, 1, 5, 8]], [0, 0.8, 1, 0.7])
        # Passive effects belong to legendary weapons only.
        passive = (values[:, :, 5] > 0).any(1)
        legendary = statics[:, 11] > 0
        np.testing.assert_array_equal(passive, legendary)

    def test_records(self):
        """Recorded fights are the same, and their reports hold every action."""
        random = np.random.default_rng(2)
        reports = []
        with VecEnv(4, threads=2, seed=6) as env, VecEnv(4, threads=2, seed=6) as other:
            env.record([0, 2])
            env.reset()
            other.reset()
            self.assertEqual(env.recorded_actions(1), -1)
            while len(reports) < 6:
                actions = [int(random.choice(np.flatnonzero(row))) for row in env.legal()]
                self.assertGreater(env.recorded_actions(0), 0)
                env.step(actions)
                other.step(actions)
                np.testing.assert_array_equal(env.floats, other.floats)
                np.testing.assert_array_equal(env.episode, other.episode)
                for row in np.flatnonzero(env.done == 1):
                    report = env.report(row)
                    self.assertEqual(report is None, row % 2 == 1)
                    if report is not None:
                        reports.append((report, env.episode[row].copy()))
                self.assertIsNone(env.report(1))
        for report, episode in reports:
            self.assertEqual(sorted(report), ["actions", "dead", "leeks", "map", "ops",
                                              "version"])
            actions = report["actions"]
            self.assertEqual(actions[0], [0])                   # START_FIGHT
            turns = [a[1] for a in actions if a[0] == 6]        # NEW_TURN, from turn 2
            self.assertEqual(turns, list(range(2, len(turns) + 2)))
            # A turn can begin before the end of the fight is seen, and the turn count goes
            # past the last turn.
            self.assertIn(turns[-1] - episode[EPISODE_FIELDS.index("turns")], (-1, 0, 1))
            leeks = [leek for leek in report["leeks"] if not leek["summon"]]
            self.assertEqual(sorted(leek["team"] for leek in leeks), [1, 2])
            self.assertEqual(len({leek["id"] for leek in report["leeks"]}),
                             len(report["leeks"]))
            winner = int(episode[EPISODE_FIELDS.index("winner")])
            dead = {int(k) - 1: v for k, v in report["dead"].items()}
            self.assertEqual(sorted(dead), [0, 1])
            if winner >= 0:
                self.assertTrue(dead[1 - winner])
                self.assertFalse(dead[winner])
        self.assertGreater(max(len(r["actions"]) for r, _ in reports), 2048)

    def test_errors(self):
        with self.assertRaises(ValueError):
            VecEnv(0)
        with self.assertRaises(ValueError):
            VecEnv(1, rewards={"unknown": 1})
        with self.assertRaises(ValueError):
            VecEnv(1, stat_weights={"luck": 1})
        with self.assertRaises(ValueError):
            VecEnv(1, semi_random=1.5)
        env = VecEnv(2)
        with self.assertRaisesRegex(RuntimeError, "not reset"):
            env.step(np.zeros(2, np.int32))
        env.reset()
        with self.assertRaises(ValueError):
            env.step(np.zeros(3, np.int32))
        illegal = np.flatnonzero(~env.legal()[1])[0]
        with self.assertRaisesRegex(RuntimeError, "environment 1.*illegal action"):
            env.step(np.array([0, illegal]))
        env.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            env.reset()

    def test_options_reach_c(self):
        # Only life: 1780 capital, hence a lot of it, and no strength.
        weights = dict.fromkeys(("strength", "wisdom", "agility", "resistance", "science",
                                 "magic", "frequency", "ram", "tp", "mp"), 0)
        with VecEnv(32, stat_weights=weights, rewards={"draw": -0.5},
                    known_probability=0) as env:
            env.reset()
            life = np.expm1(env.floats[:, 3 + 17] * 10)
            self.assertGreater(life.min(), 4000)
            while not env.done.any():
                env.step(np.zeros(32, np.int32))
            ended = env.done == 1
            np.testing.assert_allclose(env.end_rewards[ended][:, :, 3], -0.5)

    def test_known_builds(self):
        builds = load_known_builds(ROOT / "builds" / "known_builds.example.json")
        builds += load_known_builds()
        with VecEnv(8, known_builds=builds, known_probability=1) as env:
            self.assertEqual(env.known_names, [name for name, _, _ in builds])
            env.reset()
            while not env.done.any():
                env.step(np.zeros(8, np.int32))
            known = env.episode[env.done == 1][:, 8:10]
            self.assertTrue(((known >= 1) & (known <= len(builds))).all())

    def test_known_sides(self):
        """A known build fixed for each team, or drawn for one of them."""
        builds = load_known_builds(ROOT / "builds" / "known_builds.example.json")
        builds += load_known_builds()
        last = len(builds) - 1
        with VecEnv(8, seed=2, known_builds=builds, known_sides=(last, 0)) as env:
            env.reset()
            for _ in range(3):
                while not env.done.any():
                    env.step(np.zeros(8, np.int32))
                known = env.episode[env.done == 1][:, 8:10]
                self.assertTrue((known == [last + 1, 1]).all())
                env.step(np.zeros(8, np.int32))
        with VecEnv(8, seed=2, known_builds=builds, known_probability=0,
                    known_sides=(None, 1)) as env:
            env.reset()
            while not env.done.any():
                env.step(np.zeros(8, np.int32))
            known = env.episode[env.done == 1][:, 8:10]
            self.assertTrue(((known[:, 0] == 0) & (known[:, 1] == 2)).all())
        for wrong in ((0,), (0, len(builds)), (-1, 0)):
            with self.assertRaises(ValueError):
                VecEnv(1, known_builds=builds, known_sides=wrong)

    def test_dump_builds(self):
        """The builds of training as JSON: random, semi-random and known, legal, judged on the
        bars."""
        from leekrl.dump_builds import MEASURES, dump
        data = json.loads(json.dumps(dump(60, seed=3, known_probability=0.3)))
        self.assertEqual(sorted(data), ["bars", "builds", "components", "items", "known", "meta"])
        builds = data["builds"]
        self.assertEqual([b["index"] for b in builds], list(range(60)))
        self.assertEqual({b["source"] for b in builds}, {"random", "semi-random", "known"})
        names = {b["name"] for b in data["known"]}
        for build in builds + data["known"]:
            self.assertEqual(build["capital_spent"], 1780)
            self.assertLessEqual(build["chip_count"], build["ram"])
            self.assertEqual(len(build["weapons"]), 4)
            self.assertTrue(set(build["weapons"] + build["chips"]) <= set(data["items"]))
            self.assertTrue({c["name"] for c in build["components"]} <= set(data["components"]))
            if build["source"] != "known":
                self.assertTrue(all(c["alteration"] == {} for c in build["components"]))
            self.assertEqual(build["source"] == "known", build["name"] in names)
            self.assertEqual(build["reaches_bars"]["all"],
                             all(build["reaches_bars"][k] for k in MEASURES))
        # Each component keeps its own alteration; they add up to the build's.
        from leekrl import load_known_builds
        from leekrl.native import STATS
        totals = {name: dict(zip(STATS, build.altered)) for name, _, build in load_known_builds()}
        for build in data["known"]:
            summed = {}
            for component in build["components"]:
                for stat, value in component["alteration"].items():
                    summed[stat] = summed.get(stat, 0) + value
            self.assertEqual({k: v for k, v in summed.items() if v},
                             {k: v for k, v in totals[build["name"]].items() if v})
        # Known builds reach the bars they set.
        self.assertTrue(all(b["reaches_bars"]["all"] for b in data["known"]))

    def test_sides_per_environment(self):
        """Each environment can play its own pair of known builds."""
        builds = load_known_builds()
        n = len(builds)
        with VecEnv(6, seed=3, known_builds=builds, known_probability=0) as env:
            first, second = [0, 1, 2, n - 1, -1, 0], [n - 1, 0, 2, 1, -1, -1]
            env.set_sides(np.arange(6), first, second)
            env.reset()
            seen, known = np.zeros(6, bool), np.zeros((6, 2))
            while not seen.all():
                env.step(np.zeros(6, np.int32))
                ended = (env.done == 1) & ~seen
                known[ended] = env.episode[ended][:, 8:10]
                seen |= env.done == 1
            np.testing.assert_array_equal(known, np.array([first, second]).T + 1)
            with self.assertRaises(ValueError):
                env.set_sides(0, n, 0)

    def test_known_files(self):
        """Known builds come from both files, unusual ones after the others."""
        from leekrl.builds import KNOWN_FILES, known_files
        files = known_files()
        self.assertEqual([f.name for f in files], list(KNOWN_FILES))
        names = [name for name, _, _ in load_known_builds()]
        per_file = [[name for name, _, _ in load_known_builds(f)] for f in files]
        self.assertEqual(names, per_file[0] + per_file[1])
        self.assertEqual(len(names), len(set(names)))
        joined = ",".join(str(f) for f in reversed(files))
        self.assertEqual([n for n, _, _ in load_known_builds(joined)], per_file[1] + per_file[0])

    def test_wrong_known_builds(self):
        source = json.loads((ROOT / "builds" / "known_builds.example.json").read_text("utf8"))

        def refused(change, message):
            data = copy.deepcopy(source)
            change(data["builds"][0])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "builds.json"
                path.write_text(json.dumps(data), "utf8")
                with self.assertRaisesRegex(ValueError, message):
                    VecEnv(1, known_builds=load_known_builds(path)).close()

        refused(lambda b: b["weapons"].__setitem__(0, "banana"), "unknown weapons: banana")
        refused(lambda b: b["components"].pop(), "8 components expected")
        refused(lambda b: b["characteristics"].pop("mp"), "characteristics: mp")
        refused(lambda b: b["characteristics"].__setitem__("tp", 25), "capital")
        refused(lambda b: b["chips"].__setitem__(0, "resurrection"), "chip not allowed")
        refused(lambda b: b["chips"].__setitem__(0, b["chips"][1]), "duplicate chip")
        refused(lambda b: b["weapons"].__setitem__(1, "dark_katana"), "forgotten")
        refused(lambda b: b.__setitem__("name", "example_poison"), "appears twice")

    def test_import_loadout(self):
        """A loadout, as a fight report copies it, becomes the same known build."""
        from leekrl.import_build import loadout_entry
        from leekrl.native import STATS, library

        lib = library()
        for stat in range(len(STATS)):
            for bought in range(0, 700, 7):
                cost = lib.leekrl_build_cost(stat, bought)
                if cost >= 0:
                    self.assertEqual(lib.leekrl_build_points(stat, cost), bought)
        name, _, build = load_known_builds(ROOT / "builds" / "known_builds.example.json")[0]
        example = json.loads((ROOT / "builds" / "known_builds.example.json").read_text("utf-8"))
        entry = next(b for b in example["builds"] if b["name"] == name)
        weapons = entry["weapons"]
        loadout = {
            "type": "leek-wars-loadout", "version": 1, "name": "Copied",
            "weapons": ["weapon_" + w for w in weapons[1:]],
            "forgotten_weapons": ["weapon_" + weapons[0]],
            "chips": ["chip_" + c for c in entry["chips"]],
            "components": [{"slot": 7 - i, "item": c, "stats": {}}
                           for i, c in enumerate(reversed(entry["components"]))],
            "stats": {s: lib.leekrl_build_cost(i, build.bought[i])
                      for i, s in enumerate(STATS) if build.bought[i]}}
        copied, warnings = loadout_entry(loadout)
        self.assertEqual(warnings, [])
        self.assertEqual(copied["name"], "Copied")
        self.assertEqual(copied["characteristics"], entry["characteristics"])
        self.assertEqual(copied["components"], entry["components"])
        self.assertEqual(sorted(copied["weapons"]), sorted(weapons))
        self.assertEqual(copied["chips"], entry["chips"])
        # Alterations are kept, and counted in the characteristics.
        loadout["components"][0]["stats"] = {"life": 40, "magic": -50}
        altered, _ = loadout_entry(loadout)
        self.assertEqual(altered["components"][7], {"name": entry["components"][7],
                                                    "stats": {"life": 40, "magic": -50}})
        self.assertEqual(altered["characteristics"]["life"],
                         entry["characteristics"]["life"] + 40)
        for wrong, message in ((dict(loadout, type="other"), "not a Leek Wars loadout"),
                               (dict(loadout, stats={"luck": 1}), "unknown stats"),
                               (dict(loadout, stats={"tp": 31}), "cannot be spent exactly")):
            with self.assertRaisesRegex(ValueError, message):
                loadout_entry(wrong)

    def test_import_build(self):
        """A leek as the Leek Wars API describes it becomes the same known build."""
        from leekrl.import_build import add, build_entry, leek_id

        self.assertEqual(leek_id("https://leekwars.com/leek/131073"), 131073)
        self.assertEqual(leek_id("131073"), 131073)
        with self.assertRaises(ValueError):
            leek_id("https://leekwars.com/farmer/131073")
        example = json.loads((ROOT / "builds" / "known_builds.example.json").read_text("utf-8"))
        build = example["builds"][0]

        def ids(file, key):
            with open(ROOT / file, encoding="utf-8-sig") as f:
                return {item["name"]: item for item in json.load(f).values()}, key

        tables = {kind: ids(*args) for kind, args in (
            ("components", ("components.json", "template")),
            ("weapons", ("weapons.json", "item")), ("chips", ("chips.json", "id")))}
        leek = {"id": 7, "name": "Somebody", "level": 301}
        for kind, (table, key) in tables.items():
            leek[kind] = [{"template": table[n][key], "stats": None} for n in build[kind]]
        given = {stat: sum(dict(tables["components"][0][c]["stats"]).get(stat, 0)
                           for c in build["components"])
                 for stat in build["characteristics"]}
        for stat, total in build["characteristics"].items():
            leek[stat], leek[f"total_{stat}"] = total - given[stat], total
        entry, warnings = build_entry(leek, weight=2)
        self.assertEqual(warnings, [])
        self.assertEqual(entry["name"], "Somebody")
        for key in ("characteristics", "components", "weapons", "chips"):
            self.assertEqual(entry[key], build[key])
        # Altered components keep their alterations, and fights get the leek's stats.
        leek["components"][2]["stats"] = {"life": 30, "tp": 1, "science": -20, "magic": 0}
        for stat, points in leek["components"][2]["stats"].items():
            leek[f"total_{stat}"] += points
        entry, warnings = build_entry(leek)
        self.assertEqual(warnings, [])
        self.assertEqual(entry["components"][2], {"name": build["components"][2],
                                                  "stats": {"life": 30, "tp": 1,
                                                            "science": -20}})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "known_builds.json"
            add(entry, path)
            known = load_known_builds(path)
        with VecEnv(1, threads=1, known_builds=known, known_probability=1) as env:
            env.record(0)
            env.reset()
            while not env.done[0]:
                env.step([0])
            for leek_data in env.report(0)["leeks"]:
                for stat in ("life", "tp", "science", "magic", "strength"):
                    self.assertEqual(leek_data[stat], leek[f"total_{stat}"])
        leek["chips"] = [{"template": -1}]
        with self.assertRaisesRegex(ValueError, "unknown chips"):
            build_entry(leek)
        leek["weapons"] = [None] * 4
        with self.assertRaisesRegex(ValueError, "lacks weapons"):
            build_entry(leek)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "known_builds.json"
            entry, _ = build_entry({**leek, "chips": [], "weapons": [
                {"template": tables["weapons"][0][n]["item"]} for n in build["weapons"]]})
            self.assertFalse(add(entry, path))
            with self.assertRaisesRegex(ValueError, "already named"):
                add(entry, path)
            self.assertTrue(add(entry, path, replace=True))
            self.assertEqual([n for n, _, _ in load_known_builds(path)], ["Somebody"])
            entry["characteristics"]["tp"] += 1000
            with self.assertRaises(ValueError):
                add(entry, path, replace=True)
            self.assertEqual(json.loads(path.read_text("utf-8"))["builds"][0]
                             ["characteristics"]["tp"], leek["total_tp"])


if __name__ == "__main__":
    unittest.main()
