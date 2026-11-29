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


def make_bundle(folder):
    folder.mkdir(parents=True)
    split = {"seed": 42, "indices": {"train": [0], "validation": [1], "test": [2]},
             "source_image_hashes": ["a", "b", "c"], "counts": {"train": 1, "validation": 1, "test": 1}}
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
    with tarfile.open(folder / "unet_ckpt2000.tar", "w") as tf:
        add_dir(tf, "checkpoint-2000")
        add_dir(tf, "checkpoint-2000/unet")
        add_file(tf, "checkpoint-2000/unet/config.json", b"{}")
    (folder / "original_split_manifest.json").write_text(json.dumps(split), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        fsb.write_manifest(folder)


class FetchBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.bundle = self.tmp / "bundle"
        make_bundle(self.bundle)
        self.root = self.tmp / "home"
        self.a2 = self.tmp / "A2"

    def run_main(self):
        out = io.StringIO()
        with mock.patch.object(fsb, "A2_DIR", self.a2), \
                mock.patch.object(fsb, "check_offline_cache", return_value={}), \
                contextlib.redirect_stdout(out):
            fsb.main(["--url", "unused", "--root", str(self.root), "--download-dir", str(self.bundle)])
        return out.getvalue()

    def test_extracts_three_targets_and_checks_split(self):
        log = self.run_main()
        self.assertTrue((self.root / "datasets/ip2p_data/split_manifest.json").is_file())
        blob = self.root / "hf_home/hub/models--org--name/snapshots/rev/model.safetensors"
        self.assertEqual(blob.read_bytes(), b"weights")
        self.assertTrue((self.a2 / "runs/ip2p_v1/checkpoint-2000/unet/config.json").is_file())
        self.assertIn("[ok] Split khớp", log)
        self.assertIn("[skip] Đã có đủ file đúng manifest", log)

    def test_second_run_skips_extraction(self):
        self.run_main()
        log = self.run_main()
        self.assertEqual(log.count("[extract]"), 0)

    def test_truncated_or_altered_file_is_detected(self):
        found = fsb.find_bundle_files(self.bundle)
        manifest = json.loads(found[fsb.MANIFEST].read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fsb.bad_files(found, manifest), [])
            path = found["unet_ckpt2000.tar"]
            data = path.read_bytes()
            path.write_bytes(data[:-512])
            self.assertEqual(fsb.bad_files(found, manifest, skip_hash=True), ["unet_ckpt2000.tar"])
            path.write_bytes(data[:-1] + b"\x01")
            self.assertEqual(fsb.bad_files(found, manifest, skip_hash=True), [])
            self.assertEqual(fsb.bad_files(found, manifest), ["unet_ckpt2000.tar"])

    def test_split_mismatch_stops(self):
        original = self.bundle / "original_split_manifest.json"
        split = json.loads(original.read_text(encoding="utf-8"))
        split["seed"] = 43
        original.write_text(json.dumps(split), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            fsb.write_manifest(self.bundle)
        with self.assertRaises(SystemExit):
            self.run_main()


if __name__ == "__main__":
    unittest.main()
