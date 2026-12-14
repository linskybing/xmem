"""Tiny, deterministic preparation fixtures. No production inputs or machine lock."""

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np

import deep_io as io
import deep_truth as truth
import prepare_deep as deep
from experiments.common import Deadline, box_lock
from prepare_dataset import HEADER, Packed, faiss_module, index_config, reference, start_index


@contextmanager
def http_fixture(data, **controls):
    requests = []
    config = dict(etag='"a"', **controls)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            header = self.headers.get("Range", "")
            requests.append((header, self.headers.get("If-Range")))
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", header)
            if config.get("ignore") or not match:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return
            first, last = map(int, match.groups())
            self.send_response(206)
            self.send_header("Content-Length", str(last-first+1 + config.get("wrong_length", 0)))
            total = len(data) + config.get("wrong_total", 0)
            self.send_header("Content-Range", f"bytes {first}-{last}/{total}")
            if config["etag"]:
                self.send_header("ETag", config["etag"])
            if config.get("modified"):
                self.send_header("Last-Modified", config["modified"])
            self.end_headers()
            payload = data[first:last+1]
            if config.get("interrupt") == first:
                payload = payload[:-1]
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/data", config, requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


class DeepTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.base = np.arange(48, dtype="<f4").reshape(12, 4)
        self.payload = HEADER.pack(*self.base.shape) + self.base.tobytes()
        self.destination = self.root / "base.fbin"

    def test_range_resume_and_atomic_publish(self):
        with http_fixture(self.payload, interrupt=24) as (url, cfg, requests):
            with self.assertRaisesRegex(ValueError, "truncated"):
                io.download_prefix(self.destination, url, 12, 6, 4, block=16)
            part, journal = io.download_paths(self.destination)
            self.assertFalse(self.destination.exists())
            self.assertEqual(io.json_read(journal)["completed"], 24)
            self.assertTrue(part.exists())
            with part.open("ab") as stream:
                stream.write(b"bytes from an uncommitted range")
            cfg.pop("interrupt")
            requests.clear()
            meta = io.download_prefix(self.destination, url, 12, 6, 4, block=16)
            self.assertEqual(requests[:2], [("bytes=0-7", None), ("bytes=24-39", '"a"')])
            expected = HEADER.pack(6, 4) + self.base[:6].tobytes()
            self.assertEqual(self.destination.read_bytes(), expected)
            self.assertEqual(meta["sha256"], hashlib.sha256(expected).hexdigest())
            self.assertFalse(part.exists())
            self.assertEqual(io.download_prefix(self.destination, url, 12, 6, 4), meta)
            self.destination.write_bytes(expected[:-1])
            with self.assertRaises(ValueError):
                io.download_prefix(self.destination, url, 12, 6, 4)

    def test_http_rejections(self):
        for opts in ({"ignore": True}, {"wrong_total": 1}, {"wrong_length": 1}):
            with self.subTest(opts=opts), http_fixture(self.payload, **opts) as (url, _, requests):
                with self.assertRaisesRegex(ValueError, "HTTP 206"):
                    io.download_prefix(self.destination, url, 12, 6, 4)
                self.assertEqual(requests, [("bytes=0-7", None)])
        bad_header = HEADER.pack(6, 8) + self.payload[8:]
        with http_fixture(bad_header) as (url, _, _):
            with self.assertRaisesRegex(ValueError, "fbin header"):
                io.download_prefix(self.destination, url, 12, 6, 4)
        with http_fixture(self.payload) as (url, cfg, _):
            cfg["etag"] = 'W/"weak"'
            with self.assertRaisesRegex(ValueError, "lacks"):
                io.download_prefix(self.destination, url, 12, 6, 4)

    def test_source_identity_and_partial_corruption(self):
        with http_fixture(self.payload, interrupt=24) as (url, cfg, _):
            with self.assertRaises(ValueError):
                io.download_prefix(self.destination, url, 12, 6, 4, block=16)
            cfg["etag"] = '"b"'
            with self.assertRaisesRegex(ValueError, "changed"):
                io.download_prefix(self.destination, url, 12, 6, 4, block=16)
            cfg["etag"] = '"a"'
            part, _ = io.download_paths(self.destination)
            with part.open("r+b") as stream:
                stream.seek(9)
                stream.write(b"\xff")
            with self.assertRaisesRegex(ValueError, "checksum"):
                io.download_prefix(self.destination, url, 12, 6, 4, block=16)

    def test_last_modified_and_existing_output(self):
        with http_fixture(self.payload, modified="Wed, 01 Jul 2026 12:00:00 GMT") as (url, cfg, requests):
            cfg["etag"] = ""
            self.destination.write_bytes(b"unrelated")
            with self.assertRaises(FileNotFoundError):
                io.download_prefix(self.destination, url, 12, 6, 4)
            self.assertEqual(self.destination.read_bytes(), b"unrelated")
            self.assertEqual(requests, [])
            self.destination.unlink()
            io.download_prefix(self.destination, url, 12, 6, 4)
            self.assertEqual(requests[1], ("bytes=8-103", cfg["modified"]))

    def test_unowned_partial_is_preserved(self):
        part, journal = io.download_paths(self.destination)
        part.write_bytes(b"unrelated partial")
        with http_fixture(self.payload) as (url, _, _):
            io.json_write(journal, dict(url=url, effective_url=url, validator=["ETag", '"a"'],
                                        original_rows=12, rows=6, dimension=4, bytes=104,
                                        completed=0, sha256=hashlib.sha256().hexdigest()))
            with self.assertRaisesRegex(ValueError, "ownership"):
                io.download_prefix(self.destination, url, 12, 6, 4)
        self.assertEqual(part.read_bytes(), b"unrelated partial")

    def test_publication_preserves_existing_and_cleans_failure(self):
        bundle = self.root / "bundle"
        with self.assertRaises(RuntimeError):
            with io.publish(bundle, {"base": 1}) as path:
                path.write_bytes(b"partial")
                self.assertFalse(bundle.exists())
                raise RuntimeError("interrupted")
        self.assertEqual(list(self.root.iterdir()), [])
        with io.publish(bundle, {"base": 1}) as path:
            path.write_bytes(b"complete")
        self.assertEqual(io.receipt(bundle, {"base": 1}, verify=True)["bytes"], 8)
        with self.assertRaises(FileExistsError), io.publish(bundle, {}):
            self.fail("overwrote completed artifact")
        with self.assertRaises(FileExistsError):
            io.json_write(bundle / "receipt.json", {"unrelated": True})
        self.assertEqual(io.receipt(bundle, {"base": 1}, verify=True)["bytes"], 8)
        with self.assertRaises(ValueError):
            io.receipt(bundle, {"base": 2})

    def test_symlink_is_not_followed(self):
        actual, link = self.root / "protected", self.root / "link"
        actual.mkdir()
        try:
            link.symlink_to(actual, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"symlink creation unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "symlink"):
            io.json_write(link / "target", {"bad": True})
        self.assertEqual(list(actual.iterdir()), [])

    def test_preflight_and_dry_run(self):
        cli = deep.parser()
        args = cli.parse_args(["preflight"])
        available = deep.GIB
        with patch.object(deep, "available_disk", return_value=available), patch.object(
                deep, "host_available", return_value=30*available):
            report = deep.plan(self.root, args)
        self.assertEqual(report["final_artifact_bytes"]["packed"], 40960000000)
        self.assertEqual(report["final_artifact_bytes"]["base"], 38400000008)
        self.assertLess(report["remaining_free_after_peak_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "insufficient filesystem"):
            deep.guard(report)
        with patch.object(deep, "supervise", side_effect=AssertionError("lock attempted")), patch(
                "pathlib.Path.home", return_value=self.root), patch("builtins.print") as output:
            self.assertEqual(deep.main(["download", "--dry-run"]), 0)
            self.assertIn("peak_additional_disk_bytes", json.loads(output.call_args.args[0]))
            self.assertEqual(deep.main(["plan", "--name", "../sky"]), 1)
        self.assertEqual(list(self.root.iterdir()), [])

    def fbin(self, name, vectors):
        path = self.root / name
        path.write_bytes(HEADER.pack(*vectors.shape) + vectors.astype("<f4").tobytes())
        return deep.Fbin(path, vectors.shape[1])

    def test_shared_packed_layout(self):
        vectors = np.arange(23 * 96, dtype="<f4").reshape(23, 96)
        base = self.fbin("input", vectors)
        packed = self.root / "packed"
        deep.pack(base, packed, 14)
        layout = Packed(96)
        layout.validate(packed, 23, base, 4)
        self.assertEqual(packed.read_bytes()[:layout.size(20)], b"".join(
            vectors[i:i+10].tobytes() + bytes(256) for i in (0, 10)))

    def test_official_import_conversion_and_identity(self):
        vectors = np.array([[0, 0], [0, 2], [3, 0], [5, 0]], dtype="<f4")
        q = np.array([[0, 0], [4, 0]], dtype="<f4")
        base, queries = self.fbin("input", vectors), self.fbin("queries", q)
        result = self.root / "truth"
        ids = np.array([[0, 1], [2, 3]], dtype="<u4")
        distances = np.array([[0, 2], [1, 1]], dtype="<f4")
        data = HEADER.pack(2, 2) + ids.tobytes() + distances.tobytes()
        self.assertEqual(truth.official_truth(data, base, queries, 4, 2, result, "auto", tile=3),
                         "euclidean")
        self.assertEqual(result.read_bytes(), HEADER.pack(2, 2) + ids.tobytes()
                         + np.square(distances).tobytes())
        for invalid in (data[:-1], data[:8] + ids[::-1].tobytes() + data[24:],
                        data[:24] + np.array([[0, 2], [np.inf, 1]], dtype="<f4").tobytes()):
            with self.assertRaises(ValueError):
                truth.official_truth(invalid, base, queries, 4, 2, self.root / "bad")
        with self.assertRaisesRegex(ValueError, "outside|invalid"):
            truth.official_truth(data, base, queries, 3, 2, self.root / "bad", "euclidean")
        with self.assertRaisesRegex(ValueError, "differs"):
            deep.compare_queries(queries.path, {"bytes": queries.path.stat().st_size, "sha256": "different"})

    def test_exact_prefix_snapshots_resume_and_ties(self):
        vectors = np.array([[0, 0], [5, 1], [0, 0], [1, 1], [-1, -1], [.01, .01]], dtype="<f4")
        q = np.array([[0, 0], [1, 0], [5, 1]], dtype="<f4")
        base, queries = self.fbin("input", vectors), self.fbin("queries", q)
        checkpoint, snapshots, loads = self.root / "exact.npz", {}, []

        class Worker:
            def load(self, tile, first):
                loads.append(first)
                self.current, self.first = tile, first

            def search(self, batch):
                distances = np.sum((batch[:, None] - self.current) ** 2, axis=2)
                keys = (distances.view("<u4").astype("<u8") << 32) | (
                    self.first + np.arange(len(self.current), dtype="<u8"))
                return np.pad(np.sort(keys, axis=1), ((0, 0), (0, 2 - len(self.current))),
                              constant_values=truth.MISSING)

        def snapshot(rows, best):
            if best is not None:
                ids, distances = truth.unpack(best)
                oracle = reference(vectors[:rows].tolist(), q.tolist(), 2)
                np.testing.assert_array_equal(ids, [[i for _, i in row] for row in oracle])
                np.testing.assert_allclose(distances, [[d for d, _ in row] for row in oracle])
                snapshots[rows] = ids
            if rows == 2 and len(loads) == 1:
                raise RuntimeError("simulate interruption after checkpoint")

        with self.assertRaisesRegex(RuntimeError, "interruption"):
            truth.exact_prefixes(base, queries, (2, 4, 6), 2, 2, 2, 3, checkpoint, "fixture",
                                 Worker(), snapshot)
        loads.append(-1)
        truth.exact_prefixes(base, queries, (2, 4, 6), 2, 2, 2, 3, checkpoint, "fixture",
                             Worker(), snapshot)
        self.assertEqual(set(snapshots), {2, 4, 6})
        self.assertEqual(loads, [0, -1, 2, 4, 5])
        with self.assertRaisesRegex(ValueError, "provenance"):
            truth.exact_prefixes(base, queries, (2, 4, 6), 2, 2, 2, 3, checkpoint, "changed",
                                 Worker(), snapshot)

    def test_real_faiss_checkpoint_validation_and_resume(self):
        faiss = faiss_module(False)
        if faiss is None:
            self.skipTest("FAISS unavailable")
        faiss.omp_set_num_threads(1)
        base = self.fbin("input", np.random.default_rng(1).random((256, 8), dtype=np.float32))
        cfg = index_config(8, 2, 2, 2, 128, 7, 256)
        trained = self.root / "trained"
        faiss.write_index(start_index(faiss, base, 256, cfg, 19, precompute=False), str(trained))
        deep.add_indexes(faiss, base, trained, self.root, (100,), 13, cfg, {"fixture": True})
        with patch.object(base, "tiles", wraps=base.tiles) as tiles:
            deep.add_indexes(faiss, base, trained, self.root, (100, 256), 17, cfg, {"fixture": True})
            tiles.assert_called_once_with(256, 17, 100)
        index = deep.read_index(faiss, self.root / "index-256/data", mapped=True)
        deep.index_ids(faiss, index, 256)
        self.assertEqual(deep.codebook_hash(faiss, index),
                         deep.codebook_hash(faiss, deep.read_index(faiss, trained)))
        with self.assertRaises(ValueError):
            deep.validate_index(faiss, index, 8, cfg, 257)
        with self.assertRaisesRegex(ValueError, "provenance"):
            deep.add_indexes(faiss, base, trained, self.root, (100, 256), 17, cfg, {"fixture": False})

    def test_config_schema_and_suite_dry_run(self):
        path = self.root / "scalability.json"
        io.json_write(path, deep.dataset_entries(deep.EXPECTATIONS))
        suite = Path(deep.__file__).with_name("experiments") / "suite.py"
        self.assertEqual(io.json_read(path), io.json_read(suite.with_name("deep_scalability.example.json")))
        run = subprocess.run([sys.executable, "-B", str(suite), "scalability",
                              "--dry-run", "--scale-datasets", str(path)],
                             capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("index-100000000", run.stdout)
        self.assertIn("E13-throughput", run.stdout)

    def test_lock_exclusion_and_cleanup(self):
        path = self.root / "lock"
        owner = self.root / "old"
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            with box_lock(path):
                with self.assertRaisesRegex(RuntimeError, "already exists"), box_lock(path):
                    self.fail("acquired an existing lock")
                raise RuntimeError("simulated failure")
        self.assertFalse(path.exists())
        with box_lock(path):
            path.rename(owner)
            path.mkdir()
        self.assertTrue(path.is_dir())
        self.assertTrue(owner.is_dir())

    def test_supervisor_cleans_owned_scratch_after_child(self):
        root = self.root / "deep-test"
        existing = self.root / "unrelated"
        existing.mkdir()
        lock = self.root / "lock"

        def fail_child(argv, deadline, args, scratch):
            self.assertTrue(lock.is_dir())
            file = Path(scratch) / "partial"
            file.write_bytes(b"partial")
            return 2

        with patch.object(deep, "options", return_value=root), patch.object(deep, "plan"), patch.object(
                deep, "guard"), patch.object(deep, "supervise_child", side_effect=fail_child):
            self.assertEqual(deep.supervise(["pack"], Deadline(2), lambda: box_lock(lock)), 2)
        self.assertEqual([p.name for p in root.iterdir()], ["workspace.json"])
        self.assertTrue(existing.is_dir())
        self.assertFalse(lock.exists())


if __name__ == "__main__":
    unittest.main()
