"""U-Net snapshot theo mốc (train script) và ba điểm CLIP (compare.py). Chạy trên CPU với U-Net tí hon."""
import ast
import logging
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

TRAIN = Path(__file__).resolve().parents[1] / "train_instruct_pix2pix.py"


def load_train_functions(*names):
    """Lấy riêng vài hàm từ script train (không import cả script: kéo theo datasets/pandas/accelerate)."""
    module = ast.parse(TRAIN.read_text(encoding="utf-8"))
    body = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(Path=Path, shutil=shutil, torch=torch, logger=logging.getLogger("test"))
    exec(compile(ast.Module(body=body, type_ignores=[]), str(TRAIN), "exec"), namespace)
    return [namespace[n] for n in names]


parse_snapshot_steps, save_unet_snapshot = load_train_functions("parse_snapshot_steps", "save_unet_snapshot")


class SnapshotTests(unittest.TestCase):
    def test_parse_snapshot_steps(self):
        self.assertEqual(parse_snapshot_steps(None), set())
        self.assertEqual(parse_snapshot_steps("500, 1000,2000"), {500, 1000, 2000})
        with self.assertRaises(ValueError):
            parse_snapshot_steps("0,100")

    def test_snapshot_roundtrip_bf16(self):
        from diffusers import UNet2DConditionModel
        torch.manual_seed(0)
        unet = UNet2DConditionModel(sample_size=8, in_channels=8, out_channels=4, layers_per_block=1,
                                    block_out_channels=(8, 16), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                                    up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=8,
                                    attention_head_dim=2, norm_num_groups=4)
        with tempfile.TemporaryDirectory() as out:
            target = save_unet_snapshot(unet, out, 500)
            self.assertEqual(target, Path(out) / "snapshots" / "step-500" / "unet")
            self.assertFalse((target.parent / "unet.tmp").exists())
            loaded = UNet2DConditionModel.from_pretrained(target.parent, subfolder="unet", torch_dtype=torch.bfloat16)
            self.assertEqual(loaded.config.in_channels, 8)
            for (name, a), (_, b) in zip(unet.state_dict().items(), loaded.state_dict().items()):
                self.assertEqual(b.dtype, torch.bfloat16, name)
                self.assertTrue(torch.equal(a.to(torch.bfloat16), b), name)
            self.assertEqual(save_unet_snapshot(unet, out, 500), target)  # lần hai: đã có thì bỏ qua


class ClipScoreTests(unittest.TestCase):
    def test_scores(self):
        from compare import clip_scores
        source = torch.tensor([1.0, 0.0, 0.0])
        target = torch.tensor([1.0, 1.0, 0.0])
        same_direction = torch.tensor([1.0, 2.0, 0.0])
        t, i, d = clip_scores(same_direction, target, source)
        self.assertAlmostEqual(d, 1.0, places=5)          # đổi đúng hướng ảnh đích
        self.assertAlmostEqual(i, 1 / math.sqrt(5), places=5)
        self.assertAlmostEqual(t, 3 / math.sqrt(10), places=5)
        _, i, d = clip_scores(source.clone(), target, source)
        self.assertAlmostEqual(i, 1.0, places=5)           # không sửa gì: giữ nguyên ảnh gốc
        self.assertTrue(math.isnan(d))                     # và không có hướng thay đổi
        _, _, d = clip_scores(torch.tensor([1.0, -1.0, 0.0]), target, source)
        self.assertAlmostEqual(d, -1.0, places=5)          # đổi ngược hướng


if __name__ == "__main__":
    unittest.main()
