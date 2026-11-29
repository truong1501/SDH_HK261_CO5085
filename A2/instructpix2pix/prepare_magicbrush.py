"""Chuẩn bị MagicBrush (osunlp/MagicBrush, CC BY 4.0) cho cùng pipeline với ip2p_data, theo hai bước.

shrink  (máy có mạng Hugging Face; chỉ cần pyarrow + Pillow)
    Đọc các file parquet gốc (khoảng 30 GB vì ảnh PNG kèm mask), bỏ mask, đưa ảnh về cạnh dài tối đa
    512 px dạng JPEG chất lượng 95, ghi lại ba file parquet gọn: train / validation (= dev) / test.
        python prepare_magicbrush.py shrink --raw <thư mục snapshot osunlp/MagicBrush> --output magicbrush_parquet

build   (server; cần `datasets`)
    Đọc ba file parquet gọn, ép cột ảnh về kiểu Image, xáo thứ tự validation/test một lần (seed 42) để
    `--limit N` trong compare.py lấy N mẫu ngẫu nhiên chứ không phải N lượt đầu của vài ảnh, rồi
    `save_to_disk` thành DatasetDict có cột input_image / edit_prompt / edited_image như ip2p_data.
        python prepare_magicbrush.py build --parquet ~/datasets/magicbrush_parquet --output ~/datasets/magicbrush_data

Split giữ nguyên split chính thức của MagicBrush (chia theo ảnh COCO, nên không rò rỉ ảnh giữa các split).
Mỗi lượt chỉnh sửa (turn) là một cặp độc lập; với lượt > 1, ảnh nguồn là ảnh đích của lượt trước.
"""
import argparse
import io
import json
from pathlib import Path

SPLITS = {"train": "train", "validation": "dev", "test": "test"}   # tên ở đây -> tiền tố file gốc
MAX_SIDE, JPEG_QUALITY = 512, 95
COLUMNS = ["img_id", "turn_index", "source_img", "instruction", "target_img"]   # bỏ mask_img


def to_jpeg(cell):
    from PIL import Image
    image = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=JPEG_QUALITY)
    return {"bytes": out.getvalue(), "path": None}


def shrink(raw, output, batch_size=32):
    import pyarrow as pa
    import pyarrow.parquet as pq
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([("img_id", pa.string()), ("turn_index", pa.int32()), ("input_image", image_type),
                        ("edit_prompt", pa.string()), ("edited_image", image_type)])
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, prefix in SPLITS.items():
        files = sorted((raw / "data").glob(f"{prefix}-*.parquet"))
        if not files:
            raise SystemExit(f"Không thấy {prefix}-*.parquet trong {raw / 'data'}")
        target = output / f"{split}.parquet"
        tmp = target.with_suffix(".tmp")
        n = 0
        with pq.ParquetWriter(tmp, schema) as writer:
            for f in files:
                for batch in pq.ParquetFile(f).iter_batches(batch_size=batch_size, columns=COLUMNS):
                    rows = batch.to_pylist()
                    table = pa.Table.from_pylist([dict(img_id=r["img_id"], turn_index=r["turn_index"],
                                                       input_image=to_jpeg(r["source_img"]),
                                                       edit_prompt=r["instruction"].strip(),
                                                       edited_image=to_jpeg(r["target_img"])) for r in rows],
                                                 schema=schema)
                    writer.write_table(table)
                    n += len(rows)
                print(f"[{split}] {f.name}: tổng {n} mẫu")
        tmp.replace(target)
        counts[split] = n
    (output / "shrink_info.json").write_text(json.dumps(dict(
        dataset="osunlp/MagicBrush", license="CC BY 4.0", max_side=MAX_SIDE, jpeg_quality=JPEG_QUALITY,
        splits=SPLITS, counts=counts), indent=2), encoding="utf-8")
    print("Xong:", counts)


def build(parquet, output, seed=42):
    from datasets import DatasetDict, Image, load_dataset
    if output.exists():
        raise SystemExit(f"{output} đã có; xoá hoặc chọn đường dẫn khác")
    files = {split: str(parquet / f"{split}.parquet") for split in SPLITS}
    ds = load_dataset("parquet", data_files=files)
    ds = DatasetDict({split: d.cast_column("input_image", Image()).cast_column("edited_image", Image())
                      for split, d in ds.items()})
    for split in ("validation", "test"):   # thứ tự ngẫu nhiên cố định cho --limit
        ds[split] = ds[split].shuffle(seed=seed).flatten_indices()
    ds.save_to_disk(str(output))
    # Cùng định dạng manifest với prepare_data.py: chỉ số toàn cục + khoá nhóm (img_id COCO) của từng mẫu.
    keys, indices, offset = [], {}, 0
    for split in SPLITS:
        ids = ds[split]["img_id"]
        keys += ids
        indices[split] = list(range(offset, offset + len(ids)))
        offset += len(ids)
    manifest = dict(dataset="osunlp/MagicBrush", seed=seed, split_rule="official MagicBrush split (by COCO image)",
                    indices=indices, source_image_hashes=keys, counts={s: len(ds[s]) for s in SPLITS})
    (output / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print(manifest["counts"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shrink"); s.add_argument("--raw", type=Path, required=True); s.add_argument("--output", type=Path, required=True)
    b = sub.add_parser("build"); b.add_argument("--parquet", type=Path, required=True); b.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "shrink":
        shrink(args.raw.expanduser(), args.output.expanduser())
    else:
        build(args.parquet.expanduser(), args.output.expanduser())


if __name__ == "__main__":
    main()
