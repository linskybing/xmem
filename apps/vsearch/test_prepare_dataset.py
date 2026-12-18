import contextlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import prepare_dataset as ds

requires_numpy = unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy unavailable")
requires_faiss = unittest.skipUnless(importlib.util.find_spec("faiss"), "FAISS unavailable")


class DatasetTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def rows(self, name, rows, fbin=False):
        path = self.root / name
        with path.open("wb") as stream:
            if fbin:
                stream.write(ds.HEADER.pack(len(rows), len(rows[0])))
            for row in rows:
                stream.write(struct.pack(f"<{len(row)}f", *row))
        return path

    def test_input_prefix_and_headers(self):
        for mode in ("raw", "fbin"):
            rows = [(1, 2), (3, 4), (5, 6)]
            path = self.rows(mode, rows, mode == "fbin")
            source = ds.Source(mode, 2, path)
            self.assertEqual(source.count, 3)
            self.assertEqual(b"".join(source.chunks(2, 1)), struct.pack("<4f", 1, 2, 3, 4))
            with self.assertRaises(ValueError):
                list(source.chunks(4, 2))
            with path.open("ab") as stream:
                stream.write(b"0")
            with self.assertRaises(ValueError):
                ds.Source(mode, 2, path)
        bad = self.root / "bad"
        bad.write_bytes(ds.HEADER.pack(0, 2))
        with self.assertRaises(ValueError):
            ds.Source("fbin", 2, bad)
        with self.assertRaises(ValueError):
            ds.Source("fbin", 1, bad)

    def test_truncated_and_nonfinite_rows(self):
        path = self.rows("raw", [(0,), (float("nan"),)])
        source = ds.Source("raw", 1, path)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            list(source.chunks(2, 1))
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(source.chunks(2, 1))

    def test_generated_chunks_and_independent_streams(self):
        for kind in ds.DISTRIBUTIONS:
            a = ds.Source("generated", 3, count=19, seed=4, distribution=kind)
            b = ds.Source("generated", 3, count=19, seed=5, distribution=kind)
            expected = b"".join(a.chunks(19, 1))
            for chunk in (2, 4, 100):
                self.assertEqual(expected, b"".join(a.chunks(19, chunk)))
            self.assertNotEqual(expected, b"".join(b.chunks(19, 1)))
            self.assertEqual(expected[:60], b"".join(a.chunks(5, 2)))

    def test_packing_partial_page_and_independent_bytes(self):
        dim, count = 96, 25
        path = self.root / "base"
        raw = b"".join(struct.pack("<96f", *(i + j / 1024 for j in range(dim))) for i in range(count))
        path.write_bytes(raw)
        source = ds.Source("raw", dim, path)
        layout = ds.Packed(dim)
        expected = bytearray(3 * 4096)
        for i in range(count):
            at = i // 10 * 4096 + i % 10 * 384
            expected[at:at + 384] = raw[i * 384:(i + 1) * 384]
        for chunk in (1, 7, 10, 23, 100):
            packed = self.root / f"packed-{chunk}"
            layout.write(packed, source, count, chunk)
            self.assertEqual(packed.read_bytes(), expected)
            layout.validate(packed, count, source, 9)
            self.assertEqual(b"".join(ds.PackedSource(packed, dim, count).chunks(21, chunk)), raw[:21 * 384])
        expected[-1] = 1
        packed.write_bytes(expected)
        with self.assertRaisesRegex(ValueError, "padding"):
            layout.validate(packed, count)
        expected[-1] = 0
        expected[0] = 1
        packed.write_bytes(expected)
        with self.assertRaisesRegex(ValueError, "disagree with source"):
            layout.validate(packed, count, source)

    @requires_numpy
    def test_exact_tiles_against_scalar_reference(self):
        base = [(0, 0), (1, 0), (-1, 0), (1, 0), (1, 2**-20), (1, 2**-21), (1e9, 2)]
        queries = [(0, 0), (1, 0), (1e9, 1), (0, 2**-21)]
        a = ds.Source("raw", 2, self.rows("base", base))
        for nq in (1, len(queries)):
            b = ds.Source("fbin", 2, self.rows("query", queries[:nq], True))
            for k in (1, 3, len(base)):
                expected = ds.reference(base, queries[:nq], k)
                for bt, qt in ((1, 1), (2, 3), (3, 2), (7, 1), (9, 5)):
                    actual = [list(zip(d.tolist(), i.tolist()))
                              for tile in ds.exact_tiles(a, b, len(base), k, bt, qt) for d, i in tile]
                    self.assertEqual(actual, expected)

    @requires_numpy
    def test_exact_rejects_invalid_data_or_configuration(self):
        a = ds.Source("raw", 1, self.rows("base", [(0,), (float("inf"),)]))
        b = ds.Source("fbin", 1, self.rows("query", [(0,)], True))
        for count, k, bt, qt in ((1, 0, 1, 1), (1, 2, 1, 1), (1, 1, 0, 1),
                                 (1, 1, 1, 0), (3, 1, 1, 1), (2, 1, 1, 1)):
            with self.assertRaises(ValueError):
                list(ds.exact_tiles(a, b, count, k, bt, qt))

    @requires_numpy
    def test_query_and_truth_binary_format(self):
        a = ds.Source("raw", 1, self.rows("base", [(1,), (-1,), (0,)]))
        b = ds.Source("raw", 1, self.rows("query", [(0,), (1,)]))
        query, truth = self.root / "q.fbin", self.root / "t.bin"
        ds.write_queries(query, b, 1)
        ds.write_truth(truth, a, b, 3, 2, 2, 1)
        self.assertEqual(query.read_bytes(), struct.pack("<IIff", 2, 1, 0, 1))
        self.assertEqual(truth.read_bytes(), struct.pack("<6I4f", 2, 2, 2, 0, 0, 2, 0, 1, 0, 1))
        ds.validate_truth(truth, 2, 2, 3)
        for corrupt in (struct.pack("<6I4f", 2, 2, 3, 0, 0, 2, 0, 1, 0, 1),
                        struct.pack("<6I4f", 2, 2, 2, 2, 0, 2, 0, 1, 0, 1),
                        struct.pack("<6I4f", 2, 2, 2, 0, 0, 2, 1, 0, 0, 1),
                        truth.read_bytes()[:-1]):
            truth.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                ds.validate_truth(truth, 2, 2, 3)

    @requires_numpy
    def test_fixture_manifest_overwrite_and_corruption(self):
        out = self.root / "fixture"
        args = ["fixture", str(out), "--without-index"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ds.main(args), 0)
            self.assertEqual(ds.validate(out), "absent")
            self.assertEqual(ds.main(args), 1)
        self.assertEqual(ds.validate(out), "absent")
        with (out / "packed-256.bin").open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "checksum"):
            ds.validate(out)

    @requires_numpy
    def test_shared_packed_prefix_and_failure_cleanup(self):
        out = self.root / "shared"
        config = ["prepare", str(out), "--dim", "96", "--base-format", "generated",
                  "--rows", "21", "--query-format", "generated", "--query-rows", "2",
                  "--k", "3", "--without-index", "--share-packed", "--prefix", "21"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ds.main(config + ["--prefix", "11"]), 1)
            self.assertFalse(out.exists())
            with patch.object(ds, "write_truth", side_effect=OSError("injected")):
                self.assertEqual(ds.main(config + ["--prefix", "10"]), 1)
                self.assertFalse(out.exists())
            self.assertEqual(ds.main(config + ["--prefix", "10"]), 0)
        self.assertEqual(ds.validate(out), "absent")
        self.assertEqual((out / "packed.bin").stat().st_size, 3 * 4096)
        manifest = out / "manifest.json"
        contents = json.loads(manifest.read_text(encoding="utf-8"))
        contents["experiments"][1]["truth"] = contents["experiments"][0]["truth"]
        manifest.write_text(json.dumps(contents), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "one experiment"):
            ds.validate(out)

    def test_index_configuration_and_mock_incremental_add(self):
        for values in ((96, 3, 5, 8, 256, 1, 300), (96, 3, 4, 8, 255, 1, 300),
                       (96, 301, 4, 8, 256, 1, 300), (96, 3, 4, 0, 256, 1, 300)):
            with self.assertRaises(ValueError):
                ds.index_config(*values)
        self.assertEqual(ds.index_config(96, 3, 4, 8, 256, 1, 300)["metric"], "l2")

    @requires_numpy
    def test_mock_incremental_add(self):
        base = ds.Source("raw", 1, self.rows("base", [(i,) for i in range(17)]))

        class Index:
            ntotal = 0
            vectors = []

            def add(self, data):
                self.vectors.extend(data[:, 0].tolist())
                self.ntotal += len(data)

        class Faiss:
            saved = {}

            def write_index(self, index, path):
                self.saved[path] = index.ntotal, index.vectors[:]

        backend, index = Faiss(), Index()
        ds.add_prefixes(backend, index, base, {3: Path("first"), 10: Path("second"), 17: Path("last")}, 7)
        self.assertEqual(backend.saved, {name: (n, list(range(n)))
                                         for name, n in (("first", 3), ("second", 10), ("last", 17))})
        index.ntotal = 0
        index.add = lambda data: None
        with self.assertRaisesRegex(ValueError, "sequential"):
            ds.add_prefixes(backend, index, base, {17: Path("bad")}, 7)

    @requires_numpy
    @requires_faiss
    def test_real_faiss_fixture_and_loaded_trained_index(self):
        faiss = ds.faiss_module(True)
        self.addCleanup(faiss.omp_set_num_threads, faiss.omp_get_max_threads())
        faiss.omp_set_num_threads(1)
        out = self.root / "faiss-fixture"
        self.assertEqual(ds.main(["fixture", str(out)]), 0)
        self.assertEqual(ds.validate(out, require_index=True), "checked")
        smaller = self.root / "faiss-smaller"
        self.assertEqual(ds.main(["prepare", str(smaller), "--dim", "16", "--base-format", "generated",
                                  "--rows", "128", "--query-format", "generated", "--query-rows", "4",
                                  "--distribution", "clustered", "--metric", "l2", "--nlist", "1", "--m", "4",
                                  "--nbits", "8", "--train-size", "256", "--train-seed", "3",
                                  "--trained", str(out / "trained-256.faiss")]), 0)
        self.assertEqual(ds.validate(smaller, require_index=True), "checked")


if __name__ == "__main__":
    unittest.main()
