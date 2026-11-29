#!/usr/bin/env python3
"""Tải thư mục `server_bundle` (Google Drive, share bằng link) về server và giải nén cho A2.

Thư mục share gồm:
    ip2p_data.tar                 dataset đã chia train/validation/test (prepare_data.py, seed 42)
    hf_home.tar                   cache Hugging Face: timbrooks/instruct-pix2pix + openai/clip-vit-base-patch32
    unet_ckpt2000.tar             U-Net fine-tune: checkpoint-2000/unet của run ip2p_v1
    original_split_manifest.json  manifest gốc của run ip2p_v1 để đối chiếu split
    bundle_manifest.json          kích thước + sha256 của 4 file trên (kiểm tra tải đủ, không hỏng)
Cách tạo lại bundle: xem A2/docs/SERVER.md.

Cách dùng trên server (chạy từ bất kỳ đâu trong repo):
    pip install gdown
    python A2/instructpix2pix/fetch_server_bundle.py --url "https://drive.google.com/drive/folders/<ID>?usp=sharing"

Chạy lại an toàn: file đã tải đúng manifest / thư mục đã giải nén sẽ được bỏ qua.
Tạo manifest cho một thư mục bundle (người đóng gói dùng):
    python A2/instructpix2pix/fetch_server_bundle.py --write-manifest /path/to/server_bundle
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

A2_DIR = Path(__file__).resolve().parent.parent
MANIFEST = "bundle_manifest.json"
BUNDLE_FILES = ["ip2p_data.tar", "hf_home.tar", "unet_ckpt2000.tar", "original_split_manifest.json"]
HF_REPOS = ["timbrooks/instruct-pix2pix", "openai/clip-vit-base-patch32"]
CLIP_REPO = "openai/clip-vit-base-patch32"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", help="Link thư mục Google Drive đã share (Anyone with the link)")
    p.add_argument("--root", type=Path, default=Path.home(),
                   help="Nơi đặt datasets/ và hf_home/ (mặc định: thư mục home)")
    p.add_argument("--download-dir", type=Path, default=None,
                   help="Nơi lưu file tải về (mặc định: <root>/a2_bundle)")
    p.add_argument("--delete-tars", action="store_true", help="Xoá thư mục tải về sau khi giải nén xong để tiết kiệm ổ")
    p.add_argument("--skip-hash", action="store_true", help="Chỉ so kích thước với manifest, không tính sha256")
    p.add_argument("--write-manifest", type=Path, metavar="DIR",
                   help="Tạo bundle_manifest.json cho thư mục bundle DIR rồi thoát")
    args = p.parse_args(argv)
    if not args.write_manifest and not args.url:
        p.error("cần --url (hoặc --write-manifest DIR)")
    return args


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(folder):
    entries = {}
    for name in BUNDLE_FILES:
        path = folder / name
        if not path.is_file():
            sys.exit(f"Không thấy {path}")
        print(f"[hash] {name}")
        entries[name] = {"size": path.stat().st_size, "sha256": sha256(path)}
    (folder / MANIFEST).write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"[ok] Ghi {folder / MANIFEST}")
    return entries


def find_bundle_files(folder):
    """gdown có thể tạo thêm thư mục con theo tên thư mục Drive, nên tìm đệ quy."""
    found = {}
    for name in BUNDLE_FILES + [MANIFEST]:
        hits = sorted(folder.rglob(name)) if folder.exists() else []
        if hits:
            found[name] = hits[0]
    return found


def bad_files(found, manifest, skip_hash=False):
    """Tên các file thiếu hoặc sai kích thước / sha256 so với manifest."""
    bad = []
    for name in BUNDLE_FILES:
        path, expect = found.get(name), manifest[name]
        if path is None:
            bad.append(name)
        elif path.stat().st_size != expect["size"]:
            print(f"[bad] {name}: {path.stat().st_size} bytes, cần {expect['size']}")
            bad.append(name)
        elif not skip_hash:
            print(f"[hash] {name}")
            if sha256(path) != expect["sha256"]:
                print(f"[bad] {name}: sai sha256")
                bad.append(name)
    return bad


def redownload_hint(names, folder):
    lines = [f"Các file sau thiếu hoặc hỏng: {names}.",
             "gdown hay lỗi với file lớn ('Too many users have viewed or downloaded this file' / quota).",
             "Tải lại riêng từng file: trên Drive, chuột phải file > Share > Copy link, rồi chạy",
             f'  gdown --fuzzy "<link file>" -O {folder}/',
             "và chạy lại script này (file đã đúng sẽ được bỏ qua). Nếu vẫn báo quota, đợi vài giờ rồi thử lại."]
    return "\n".join(lines)


def check_disk(root, manifest, already, delete_tars):
    """Cần chỗ cho phần còn phải tải + phần giải nén (tar không nén nên xấp xỉ bằng kích thước tar)."""
    total = sum(manifest[n]["size"] for n in BUNDLE_FILES)
    to_download = sum(manifest[n]["size"] for n in BUNDLE_FILES if n not in already)
    need = to_download + total if not delete_tars else max(to_download, total)
    probe = root
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    print(f"[disk] cần khoảng {need / 2**30:.1f} GiB, còn trống {free / 2**30:.1f} GiB tại {probe}")
    if free < need:
        sys.exit("Không đủ chỗ trống. Đổi --root/--download-dir sang ổ khác.")


def download(url, folder, skip_hash=False):
    found = find_bundle_files(folder)
    if MANIFEST in found and set(BUNDLE_FILES) <= set(found):
        manifest = json.loads(found[MANIFEST].read_text(encoding="utf-8"))
        if not bad_files(found, manifest, skip_hash):
            print(f"[skip] Đã có đủ file đúng manifest trong {folder}")
            return found
    try:
        import gdown
    except ImportError:
        sys.exit("Thiếu gdown. Chạy: pip install gdown")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {folder}")
    # use_cookies=False: tải như người dùng ẩn danh, chỉ cần link share "Anyone with the link".
    # resume (gdown >= 5): tải tiếp file dở dang; remaining_ok chỉ có ở gdown cũ (giới hạn 50 file).
    import inspect
    supported = inspect.signature(gdown.download_folder).parameters
    extra = {k: True for k in ("resume", "remaining_ok") if k in supported}
    try:
        gdown.download_folder(url=url, output=str(folder), quiet=False, use_cookies=False, **extra)
    except Exception as exc:  # gdown ném lỗi riêng khi hết quota / link sai
        print(f"[warn] gdown lỗi: {type(exc).__name__}: {exc}")
    found = find_bundle_files(folder)
    if MANIFEST not in found:
        sys.exit(f"Không tải được {MANIFEST}. Kiểm tra link và quyền share (Anyone with the link, Viewer).")
    manifest = json.loads(found[MANIFEST].read_text(encoding="utf-8"))
    bad = bad_files(found, manifest, skip_hash)
    if bad:
        for name in bad:
            if name in found:
                found[name].unlink()  # xoá bản hỏng để lần sau gdown tải lại từ đầu
        sys.exit(redownload_hint(bad, folder))
    return found


def safe_extractall(tf, dest):
    if hasattr(tarfile, "data_filter"):  # Python 3.12+, 3.11.4+, 3.10.12+
        tf.extractall(dest, filter="data")  # chặn đường dẫn tuyệt đối / '..' trong tar
    else:
        tf.extractall(dest)


def extract(tar_path, dest, marker):
    """Giải nén tar vào dest; bỏ qua nếu `marker` (đường dẫn kết quả) đã tồn tại."""
    if marker.exists():
        print(f"[skip] {marker} đã tồn tại")
        return
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {tar_path.name} -> {dest}")
    with tarfile.open(tar_path) as tf:
        safe_extractall(tf, dest)
    if not marker.exists():
        sys.exit(f"Giải nén {tar_path.name} xong nhưng không thấy {marker}")


def check_split(new_manifest, original_manifest):
    new = json.loads(new_manifest.read_text(encoding="utf-8"))
    old = json.loads(original_manifest.read_text(encoding="utf-8"))
    keys = ["seed", "indices", "source_image_hashes"]
    diff = [k for k in keys if new.get(k) != old.get(k)]
    if diff:
        sys.exit(f"Split KHÔNG khớp run ip2p_v1 ở: {diff}. Không so sánh kết quả với báo cáo cũ.")
    print(f"[ok] Split khớp run ip2p_v1: {new.get('counts')}")


def check_offline_cache(hf_home):
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[warn] Chưa cài huggingface_hub; bỏ qua kiểm tra cache (cài requirements.txt rồi chạy lại).")
        return {}
    paths = {}
    for repo in HF_REPOS:
        try:
            paths[repo] = Path(snapshot_download(repo, local_files_only=True))
        except Exception as exc:  # LocalEntryNotFoundError, v.v.
            sys.exit(f"Cache không có {repo} ({type(exc).__name__}). Kiểm tra hf_home.tar trên Drive.")
        print(f"[ok] Cache offline có {repo}: {paths[repo]}")
    return paths


def check_torch_for_clip(clip_snapshot):
    """CLIP chỉ có pytorch_model.bin: Transformers 4.57 chỉ nạp .bin khi torch >= 2.6."""
    if clip_snapshot is None or any(clip_snapshot.glob("*.safetensors")):
        return
    try:
        import torch
    except ImportError:
        print("[warn] Chưa cài torch. CLIP trong cache chỉ có .bin nên cần torch >= 2.6.")
        return
    version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if version < (2, 6):
        sys.exit(f"torch {torch.__version__} < 2.6: Transformers 4.57 sẽ từ chối nạp CLIP dạng .bin. "
                 "Nâng torch (bản tương thích driver GPU) rồi chạy lại.")
    print(f"[ok] torch {torch.__version__} nạp được CLIP dạng .bin")


def main(argv=None):
    args = parse_args(argv)
    if args.write_manifest:
        write_manifest(args.write_manifest.expanduser().resolve())
        return
    root = args.root.expanduser().resolve()
    dl = (args.download_dir or root / "a2_bundle").expanduser().resolve()
    datasets_dir, hf_home = root / "datasets", root / "hf_home"
    data_dir = datasets_dir / "ip2p_data"
    unet_dir = A2_DIR / "runs" / "ip2p_v1" / "checkpoint-2000" / "unet"

    existing = find_bundle_files(dl)
    if MANIFEST in existing:
        manifest = json.loads(existing[MANIFEST].read_text(encoding="utf-8"))
        check_disk(root, manifest, existing, args.delete_tars)
    files = download(args.url, dl, args.skip_hash)
    extract(files["ip2p_data.tar"], datasets_dir, data_dir)
    extract(files["hf_home.tar"], root, hf_home)
    extract(files["unet_ckpt2000.tar"], unet_dir.parent.parent, unet_dir)

    # A2_JupyterHub_Probe.ipynb đọc ~/datasets/ip2p_probe: trỏ tên đó về cùng dữ liệu.
    probe = datasets_dir / "ip2p_probe"
    if not probe.exists() and not probe.is_symlink():
        try:
            probe.symlink_to(data_dir.name)
            print(f"[link] {probe} -> {data_dir.name}")
        except OSError as exc:  # ví dụ Windows không có quyền tạo symlink
            print(f"[warn] Không tạo được {probe} ({exc}); trong notebook probe hãy đặt DATA = {data_dir}")

    check_split(data_dir / "split_manifest.json", files["original_split_manifest.json"])
    paths = check_offline_cache(hf_home)
    check_torch_for_clip(paths.get(CLIP_REPO))

    if args.delete_tars:
        shutil.rmtree(dl)
        print(f"[clean] Đã xoá {dl}")

    print("\nXong. Trước khi chạy code A2 (shell hoặc ~/.bashrc):")
    print(f'  export HF_HOME="{hf_home}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1')
    print("Ví dụ đánh giá:")
    print(f"  cd {A2_DIR / 'instructpix2pix'}")
    print(f"  python compare.py --data {data_dir} --split validation --limit 20 --output ../runs/server_pretrained_val")
    print(f"  python compare.py --data {data_dir} --split validation --limit 20 "
          f"--unet ../runs/ip2p_v1/checkpoint-2000 --output ../runs/server_finetuned_val")


if __name__ == "__main__":
    main()
