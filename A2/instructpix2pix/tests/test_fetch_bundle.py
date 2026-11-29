"""Kiểm tra fetch_server_bundle.py trên một bundle giả nhỏ (không cần mạng, GPU hay gdown)."""
import contextlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fetch_server_bundle as fsb


def add_file(tf, name, data=b"x"):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def add_dir(tf, name):
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE
    tf.addfile(info)


def make_bundle(folder, split):
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(folder / "ip2p_data.tar", "w") as tf:
        add_dir(tf, "ip2p_data")
        add_file(tf, "ip2p_data/split_manifest.json", json.dumps(split).encode())
    with tarfile.open(folder / "hf_home.tar", "w") as tf:
        repo = "hf_home/hub/models--org--name"
        for d in ["hf_home", "hf_home/hub", repo, f"{repo}/blobs", f"{repo}/snapshots", f"{repo}/snapshots/rev"]:
            add_dir(tf, d)
        add_file(tf, f"{repo}/blobs/abc", b"weights")
        link = tarfile.TarInfo(f"{repo}/snapshots/rev/model.safetensors")
        link.type, link.linkname = tarfile.SYMTYPE, "../../blobs/abc"  # symlink tương đối như hub cache
        tf.addfile(link)
    with contextlib.redirect_stdout(io.StringIO()):
        fsb.write_manifest(folder)


GOOD_SPLIT = {"seed": 42, "indices": {"train": [0, 1], "validation": [2], "test": [3]},
              "source_image_hashes": ["a", "a", "b", "c"], "counts": {"train": 2, "validation": 1, "test": 1}}


class FetchBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.bundle = self.tmp / "bundle"
        self.root = self.tmp / "home"

    def run_main(self):
        out = io.StringIO()
        with mock.patch.object(fsb, "check_offline_cache", return_value={}), contextlib.redirect_stdout(out):
            fsb.main(["--url", "unused", "--root", str(self.root), "--download-dir", str(self.bundle)])
        return out.getvalue()

    def test_extracts_and_checks_split(self):
        make_bundle(self.bundle, GOOD_SPLIT)
        log = self.run_main()
        self.assertTrue((self.root / "datasets/ip2p_data/split_manifest.json").is_file())
        blob = self.root / "hf_home/hub/models--org--name/snapshots/rev/model.safetensors"
        self.assertEqual(blob.read_bytes(), b"weights")
        self.assertIn("không rò rỉ", log)
        self.assertIn("[skip] Đã có đủ file đúng manifest", log)

    def test_second_run_skips_extraction(self):
        make_bundle(self.bundle, GOOD_SPLIT)
        self.run_main()
        self.assertEqual(self.run_main().count("[extract]"), 0)

    def test_truncated_or_altered_file_is_detected(self):
        make_bundle(self.bundle, GOOD_SPLIT)
        found = fsb.find_bundle_files(self.bundle)
        manifest = json.loads(found[fsb.MANIFEST].read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fsb.bad_files(found, manifest), [])
            path = found["hf_home.tar"]
            data = path.read_bytes()
            path.write_bytes(data[:-512])
            self.assertEqual(fsb.bad_files(found, manifest, skip_hash=True), ["hf_home.tar"])
            path.write_bytes(data[:-1] + b"\x01")
            self.assertEqual(fsb.bad_files(found, manifest, skip_hash=True), [])
            self.assertEqual(fsb.bad_files(found, manifest), ["hf_home.tar"])

    def test_leaking_split_stops(self):
        leaky = dict(GOOD_SPLIT, source_image_hashes=["a", "b", "a", "c"])  # ảnh 'a' ở cả train và validation
        make_bundle(self.bundle, leaky)
        with self.assertRaises(SystemExit):
            self.run_main()


if __name__ == "__main__":
    unittest.main()
