"""prepare_magicbrush.py trên parquet giả cùng schema MagicBrush (shrink chỉ cần pyarrow + Pillow)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pa = None

import prepare_magicbrush as pm


def png(size, color):
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return {"bytes": out.getvalue(), "path": None}


def write_raw(raw):
    (raw / "data").mkdir(parents=True)
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([("img_id", pa.string()), ("turn_index", pa.int32()), ("source_img", image),
                        ("mask_img", image), ("instruction", pa.string()), ("target_img", image)])
    plan = {"train": ["a", "a", "b"], "dev": ["c"], "test": ["d", "e"]}
    for prefix, ids in plan.items():
        rows = [dict(img_id=i, turn_index=k + 1, source_img=png((640, 480), "red"), mask_img=png((640, 480), "white"),
                     instruction=f" make it blue {k} ", target_img=png((640, 480), "blue")) for k, i in enumerate(ids)]
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), raw / "data" / f"{prefix}-00000-of-00001.parquet")
    return plan


@unittest.skipIf(pa is None, "cần pyarrow")
class PrepareMagicBrushTests(unittest.TestCase):
    def test_shrink_drops_mask_resizes_and_renames(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp) / "raw", Path(tmp) / "out"
            plan = write_raw(raw)
            with contextlib.redirect_stdout(io.StringIO()):
                pm.shrink(raw, out)
            info = json.loads((out / "shrink_info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["counts"], {"train": 3, "validation": 1, "test": 2})
            table = pq.read_table(out / "train.parquet")
            self.assertEqual(table.column_names, ["img_id", "turn_index", "input_image", "edit_prompt", "edited_image"])
            self.assertEqual(table.column("img_id").to_pylist(), plan["train"])
            self.assertEqual(table.column("edit_prompt").to_pylist()[0], "make it blue 0")
            from PIL import Image
            img = Image.open(io.BytesIO(table.column("input_image").to_pylist()[0]["bytes"]))
            self.assertEqual((img.format, max(img.size)), ("JPEG", 512))

    @unittest.skipIf(sys.version_info >= (3, 14), "datasets 3.6.0 chưa hỗ trợ pickle của Python 3.14")
    def test_build_matches_ip2p_layout(self):
        try:
            import datasets  # noqa: F401  (cần trên server; một số máy Windows chặn DLL của pandas)
        except Exception as exc:
            self.skipTest(f"datasets không import được: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            raw, out, data = Path(tmp) / "raw", Path(tmp) / "out", Path(tmp) / "data"
            write_raw(raw)
            with contextlib.redirect_stdout(io.StringIO()):
                pm.shrink(raw, out)
                pm.build(out, data)
            from datasets import load_from_disk
            ds = load_from_disk(str(data))
            self.assertEqual({k: len(v) for k, v in ds.items()}, {"train": 3, "validation": 1, "test": 2})
            self.assertEqual(ds["validation"][0]["input_image"].mode, "RGB")
            m = json.loads((data / "split_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(m["source_image_hashes"]), 6)


if __name__ == "__main__":
    unittest.main()
