"""Comprehensive unit, integration, security, two-tier caching, and acceptance tests."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.__main__ import build_parser
from app.config import config_path, create_config, load_settings, split_bind
from app.lttb import lttb_downsample
from app.main import create_app
from app.store import LogStore
from tests.tfevents_writer import (
    encode_histogram_event,
    encode_scalar_event,
    encode_tfrecord,
    write_scalar_records,
)


class TestTensorBoardMobileViewer(unittest.TestCase):
    def test_recursive_scan_hidden_dir_and_symlink_escape_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs"
            outside = Path(tmp) / "outside_secret"
            root.mkdir()
            outside.mkdir()

            write_scalar_records(
                root / "exp1" / "events.out.tfevents.100",
                [("train/loss", 1, 1.0, 1000.0)],
            )
            write_scalar_records(
                root / "group" / "exp2" / "events.out.tfevents.200",
                [("val/loss", 1, 0.8, 2000.0)],
            )
            write_scalar_records(
                root / ".hidden_run" / "events.out.tfevents.300",
                [("train/loss", 1, 0.5, 3000.0)],
            )
            write_scalar_records(
                outside / "events.out.tfevents.400",
                [("train/loss", 1, 0.1, 4000.0)],
            )
            os.symlink(outside, root / "escape_link")

            store = LogStore(root, min_rescan_interval=0.0, cache_dir=None, workers=1)
            runs = store.get_runs()
            self.assertEqual([r["run"] for r in runs], ["group/exp2", "exp1"])

    def test_duplicate_step_resolution_three_tier_tiebreak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "resumed_run"

            write_scalar_records(
                run_dir / "events.out.tfevents.100",
                [
                    ("train/loss", 1, 1.5, 1000.0),
                    ("train/loss", 2, 2.1, 1010.0),
                    ("train/loss", 3, 3.1, 1020.0),
                    ("train/loss", 3, 3.9, 1020.0),
                ],
            )
            write_scalar_records(
                run_dir / "events.out.tfevents.200",
                [
                    ("train/loss", 1, 1.2, 1050.0),
                    ("train/loss", 2, 2.8, 1010.0),
                    ("train/loss", 4, 0.4, 1060.0),
                ],
            )

            store = LogStore(root, min_rescan_interval=0.0, cache_dir=None, workers=1)
            res = store.get_series_batch([("resumed_run", "train/loss", None, None)])
            pts = res[0]["points"]
            # The second file rewinds to step 1: a new branch sharing nothing
            self.assertEqual([p[0] for p in pts], [1, 2, 4])
            self.assertAlmostEqual(pts[0][1], 1.2, places=5)
            self.assertAlmostEqual(pts[1][1], 2.8, places=5)
            old = store.get_series_batch([("resumed_run", "train/loss", None, 1)])[0]["points"]
            self.assertEqual([p[0] for p in old], [1, 2, 3])
            self.assertAlmostEqual(old[2][1], 3.9, places=5)  # later record wins

    def test_stitched_continuous_relative_time_across_split_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "paused_run"

            write_scalar_records(
                run_dir / "events.out.tfevents.100",
                [
                    ("train/loss", 1, 1.0, 1000.0),
                    ("train/loss", 2, 0.8, 1010.0),
                    ("train/loss", 3, 0.6, 1020.0),
                ],
            )
            write_scalar_records(
                run_dir / "events.out.tfevents.200",
                [
                    ("train/loss", 4, 0.5, 37020.0),
                    ("train/loss", 5, 0.4, 37030.0),
                ],
            )

            store = LogStore(root, min_rescan_interval=0.0, cache_dir=None, workers=1)
            pts = store.get_series_batch([("paused_run", "train/loss", None, None)])[0]["points"]
            self.assertEqual([p[3] for p in pts], [0.0, 10.0, 20.0, 30.0, 40.0])

    def test_two_tier_sqlite_meta_cache_and_lazy_series_loading(self) -> None:
        """Warm startup uses SQLite (size, mtime_ns) index without loading series into RAM."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs"
            cache_dir = Path(tmp) / "cache"
            root.mkdir()

            for i in range(4):
                write_scalar_records(
                    root / f"run_{i}" / f"events.out.tfevents.{100 + i}",
                    [
                        ("train/loss", 1, 1.0 - i * 0.1, 1000.0 + i),
                        ("train/loss", 2, 0.8 - i * 0.1, 1010.0 + i),
                    ],
                )

            # Cold start builds SQLite meta index + per-file caches
            store1 = LogStore(root, min_rescan_interval=0.0, cache_dir=cache_dir, workers=2)
            self.assertEqual(len(store1.get_runs()), 4)
            self.assertTrue((cache_dir / "meta_index.sqlite").is_file())
            self.assertEqual(len(list(root.rglob("*.sqlite"))), 0)
            self.assertEqual(len(list(root.rglob("*.bin"))), 0)

            # Append a new step to run_0 before warm restart
            write_scalar_records(
                root / "run_0" / "events.out.tfevents.100",
                [("train/loss", 3, 0.5, 1020.0)],
                mode="ab",
            )

            # Warm start: metadata available immediately, NO run series loaded into RAM yet
            store2 = LogStore(root, min_rescan_interval=0.0, cache_dir=cache_dir, workers=2)
            self.assertTrue(all(not r.series_loaded for r in store2._runs.values()))
            runs_meta = {r["run"]: r for r in store2.get_runs()}
            self.assertEqual(runs_meta["run_0"]["max_step"], 3)
            self.assertEqual(runs_meta["run_1"]["max_step"], 2)

            # Requesting series for run_0 loads ONLY run_0 lazily
            pts0 = store2.get_series_batch([("run_0", "train/loss", None, None)])[0]["points"]
            self.assertEqual([p[0] for p in pts0], [1, 2, 3])
            self.assertAlmostEqual(pts0[-1][1], 0.5, places=5)
            self.assertTrue(store2._runs["run_0"].series_loaded)
            self.assertFalse(store2._runs["run_1"].series_loaded)

    def test_rewritten_file_discards_cache(self) -> None:
        """On restart, a bigger rewrite of the same file must not be tailed onto stale data."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "logs"
            cache_dir = Path(tmp) / "cache"
            path = root / "run" / "events.out.tfevents.100"
            write_scalar_records(path, [("old", 1, 1.0, 1000.0)])

            def steps(store: LogStore, tag: str) -> list[int]:
                batch = store.get_series_batch([("run", tag, None, None)])
                return [p[0] for p in batch[0]["points"]]

            def open_store() -> LogStore:
                return LogStore(root, min_rescan_interval=0.0, cache_dir=cache_dir, workers=1)

            live = open_store()
            self.assertEqual(steps(live, "old"), [1])
            write_scalar_records(path, [("new", 2, 2.0, 2000.0), ("new", 3, 3.0, 2001.0)])
            restarted = open_store()
            self.assertEqual(steps(restarted, "old"), [])
            self.assertEqual(steps(restarted, "new"), [2, 3])

    def test_tf2_tensor_scalars_and_ignore_non_scalars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ev_file = root / "tf2_run" / "events.out.tfevents.100"
            ev_file.parent.mkdir(parents=True)
            with ev_file.open("wb") as fh:
                fh.write(
                    encode_tfrecord(
                        encode_scalar_event("val/acc", 10, 0.92, 1700000000.0, as_tf2_tensor=True)
                    )
                )
                fh.write(
                    encode_tfrecord(
                        encode_histogram_event("weights/layer1", 10, 1700000001.0)
                    )
                )

            store = LogStore(root, min_rescan_interval=0.0, cache_dir=None, workers=1)
            tags = [t["tag"] for t in store.get_tags()]
            self.assertEqual(tags, ["val/acc"])
            pts = store.get_series_batch([("tf2_run", "val/acc", None, None)])[0]["points"]
            self.assertEqual(len(pts), 1)
            self.assertAlmostEqual(pts[0][1], 0.92, places=5)

    def test_incomplete_trailing_record_and_incremental_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ev_file = root / "live_run" / "events.out.tfevents.100"
            ev_file.parent.mkdir(parents=True)

            rec1 = encode_tfrecord(encode_scalar_event("train/loss", 1, 1.0, 1000.0))
            rec2 = encode_tfrecord(encode_scalar_event("train/loss", 2, 0.5, 1010.0))

            with ev_file.open("wb") as fh:
                fh.write(rec1)
                fh.write(rec2[:10])

            store = LogStore(root, min_rescan_interval=0.0, cache_dir=None, workers=1)
            pts = store.get_series_batch([("live_run", "train/loss", None, None)])[0]["points"]
            self.assertEqual(len(pts), 1)
            self.assertEqual(pts[0][0], 1)

            with ev_file.open("ab") as fh:
                fh.write(rec2[10:])

            inc = store.get_series_batch([("live_run", "train/loss", 1, None)])[0]["points"]
            self.assertEqual(len(inc), 1)
            self.assertEqual(inc[0][0], 2)
            self.assertAlmostEqual(inc[0][1], 0.5, places=5)

            write_scalar_records(
                root / "live_run_2" / "events.out.tfevents.200",
                [("train/loss", 1, 0.9, 2000.0)],
            )
            runs = store.get_runs()
            self.assertEqual([r["run"] for r in runs], ["live_run_2", "live_run"])

    def test_lttb_downsampling_preserves_endpoints_and_limit(self) -> None:
        pts = [
            (i, float((i % 97) * 0.1 + i * 0.001), 1000.0 + i, float(i))
            for i in range(50_000)
        ]
        sampled = lttb_downsample(pts, 1500)
        self.assertEqual(len(sampled), 1500)
        self.assertEqual(sampled[0], pts[0])
        self.assertEqual(sampled[-1], pts[-1])
        steps = [p[0] for p in sampled]
        self.assertEqual(steps, sorted(steps))

    def test_api_endpoints_english_ui_and_new_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scalar_records(
                root / "run_old" / "events.out.tfevents.100",
                [
                    ("misc_metric", 1, 5.0, 1000.0),
                    ("train/loss", 1, 1.0, 1000.0),
                    ("val/loss", 1, 1.1, 1000.0),
                ],
            )
            write_scalar_records(
                root / "run_new" / "events.out.tfevents.200",
                [
                    ("eval/f1", 1, 0.85, 2000.0),
                    ("train/acc", 1, 0.7, 2000.0),
                    ("val/acc", 1, 0.75, 2000.0),
                ],
            )

            app = create_app(root, min_rescan_interval=0.0, cache_dir=None, workers=1)
            client = TestClient(app)

            r_idx = client.get("/")
            self.assertEqual(r_idx.status_code, 200)
            html = r_idx.text
            self.assertIn('<html lang="en">', html)
            self.assertIn("echarts.min.js", html)
            self.assertIn("Outliers", html)  # button cycles: Outliers: Off / Base / All (#11)
            self.assertIn("Base Range", html)
            self.assertIn("Global", html)
            self.assertIn('<script type="module" src="/js/main.js">', html)
            self.assertNotIn("__TREND_MODEL_TS__", html)
            self.assertRegex(html, r'data-trend-model-ts="\d+"')
            self.assertIsNone(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", html))

            static_js = Path(__file__).parent.parent / "app" / "static" / "js"
            modules = sorted(p.name for p in static_js.glob("*.js"))
            self.assertIn("main.js", modules)
            for name in modules:
                r_js = client.get(f"/js/{name}")
                self.assertEqual(r_js.status_code, 200, name)
                self.assertIn("javascript", r_js.headers["content-type"])
                self.assertEqual(r_js.headers["cache-control"], "no-cache")
                self.assertIsNone(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", r_js.text), name)
                # every relative import must resolve to a served module
                for target in re.findall(r'from "\./([^"]+)"', r_js.text):
                    self.assertIn(target, modules, f"{name} imports {target}")

            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["run_count"], 2)

            r_runs = client.get("/api/runs")
            self.assertEqual(r_runs.status_code, 200)
            self.assertEqual([r["run"] for r in r_runs.json()], ["run_new", "run_old"])

            r_tags = client.get("/api/tags")
            self.assertEqual(r_tags.status_code, 200)
            tag_names = [t["tag"] for t in r_tags.json()["tags"]]
            self.assertEqual(
                tag_names,
                ["val/acc", "val/loss", "train/acc", "train/loss", "eval/f1", "misc_metric"],
            )

            r_series = client.post(
                "/api/series",
                json={
                    "requests": [
                        {"run": "run_new", "tag": "val/acc"},
                        {"run": "run_old", "tag": "val/loss"},
                    ],
                    "max_points": 1500,
                },
            )
            self.assertEqual(r_series.status_code, 200)
            body = r_series.json()
            self.assertEqual(len(body), 2)
            self.assertEqual(len(body[0]["points"][0]), 4)
            self.assertAlmostEqual(body[0]["points"][0][1], 0.75, places=5)
            self.assertEqual(body[0]["points"][0][3], 0.0)


class ConfigTest(unittest.TestCase):
    def test_config_is_created_once_and_cli_overrides_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}):
                unset = vars(build_parser().parse_args([]))
                first = vars(build_parser().parse_args(["--logdir", tmp, "--port", "9000"]))
                _, new = load_settings(first)
                self.assertEqual(new, {"logdir": [tmp], "bind": "127.0.0.1:9000"})
                create_config(new)
                saved = config_path().read_text()

                cfg, new = load_settings(unset)
                self.assertIsNone(new)
                self.assertEqual((cfg["logdir"], cfg["bind"]), ([tmp], "127.0.0.1:9000"))

                cli = vars(build_parser().parse_args(["--host", "::1"]))
                self.assertEqual(load_settings(cli)[0]["bind"], "[::1]:9000")
                self.assertEqual(split_bind("[::1]:9000"), ("::1", 9000))
                self.assertEqual(config_path().read_text(), saved)

                config_path().write_text('{"prot": 1}')
                with self.assertRaises(ValueError):
                    load_settings(unset)

    def test_several_logdirs_prefix_run_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / "a" / "logs", Path(tmp) / "b" / "logs"]
            for d in dirs:
                write_scalar_records(d / "run" / "events.out.tfevents.1", [("x", 1, 1.0, 1.0)])
            store = LogStore([str(d) for d in dirs], cache_dir=None, workers=1)
            self.assertEqual({r["run"] for r in store.get_runs()}, {"logs/run", "logs(2)/run"})


if __name__ == "__main__":
    unittest.main()

class TestRunBranches(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wall_time = 1000.0

    def write(self, index: int, steps: list[int], tag: str = "train/loss") -> None:
        """One event file logging `steps`, valued file index * 1000 + step."""
        records = []
        for step in steps:
            self.wall_time += 1.0
            records.append((tag, step, float(index * 1000 + step), self.wall_time))
        write_scalar_records(
            self.root / "run" / f"events.out.tfevents.{index}", records, mode="ab"
        )

    def store(self) -> LogStore:
        return LogStore(self.root, min_rescan_interval=0.0, cache_dir=None, workers=1)

    def values(self, store: LogStore, branch: int | None, tag: str = "train/loss") -> list[int]:
        points = store.get_series_batch([("run", tag, None, branch)])[0]["points"]
        return [int(p[1]) for p in points]

    def heads(self, store: LogStore) -> list[tuple[int, int, bool]]:
        run = store.get_runs()[0]
        return [(b["id"], b["max_step"], b["is_default"]) for b in run["branches"]]

    def test_single_file_and_continuation_stay_one_branch(self) -> None:
        self.write(1, [1, 2])
        self.write(2, [3, 4])
        store = self.store()
        self.assertEqual(self.heads(store), [(1, 4, True)])
        self.assertEqual(self.values(store, None), [1001, 1002, 2003, 2004])

    def test_resume_shares_prefix_and_keeps_the_old_head(self) -> None:
        self.write(1, [1, 2, 3, 4, 5])
        self.write(2, [3, 4])
        store = self.store()
        self.assertEqual(self.heads(store), [(1, 5, False), (2, 4, True)])
        self.assertEqual(store.get_runs()[0]["max_step"], 4)
        self.assertEqual(self.values(store, None), [1001, 1002, 2003, 2004])
        self.assertEqual(self.values(store, 1), [1001, 1002, 1003, 1004, 1005])
        self.assertEqual(self.values(store, 99), self.values(store, None))

    def test_full_restart_shares_nothing(self) -> None:
        self.write(1, [0, 1, 2])
        self.write(2, [0, 1])
        store = self.store()
        self.assertEqual(self.values(store, 2), [2000, 2001])
        self.assertEqual(self.values(store, 1), [1000, 1001, 1002])

    def test_three_rewinds_make_four_branches(self) -> None:
        self.write(1, [1, 2, 3, 4, 5, 6])
        self.write(2, [5, 6, 7])
        self.write(3, [3, 4])  # further back than the previous rewind
        self.write(4, [4, 5])
        store = self.store()
        self.assertEqual(
            self.heads(store), [(1, 6, False), (2, 7, False), (3, 4, False), (4, 5, True)]
        )
        self.assertEqual(self.values(store, 2), [1001, 1002, 1003, 1004, 2005, 2006, 2007])
        self.assertEqual(self.values(store, 4), [1001, 1002, 3003, 4004, 4005])

    def test_tag_not_yet_logged_after_resume_is_cut_at_the_rewind(self) -> None:
        self.write(1, [1, 2, 3, 4])
        self.write(1, [2, 4], tag="val/loss")
        self.write(2, [3])
        self.assertEqual(self.values(self.store(), None, "val/loss"), [1002])

    def test_live_rewind_adds_a_branch_and_refreshes_the_cache(self) -> None:
        self.write(1, [1, 2, 3])
        store = self.store()
        self.assertEqual(self.values(store, None), [1001, 1002, 1003])
        self.write(2, [2])
        self.assertEqual(self.values(store, None), [1001, 2002])
        self.write(2, [3])
        self.assertEqual(self.values(store, None), [1001, 2002, 2003])
        self.assertEqual(self.values(store, 1), [1001, 1002, 1003])
