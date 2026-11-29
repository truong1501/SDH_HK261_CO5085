#!/usr/bin/env python3
"""Tải thư mục `server_bundle` (Google Drive, share bằng link) về server và giải nén cho A2.

Thư mục share gồm:
    ip2p_data.tar            dataset đã chia train/validation/test (prepare_data.py, seed 42)
    hf_home.tar              cache Hugging Face: timbrooks/instruct-pix2pix + openai/clip-vit-base-patch32
    magicbrush_parquet.tar   (tuỳ chọn) MagicBrush đã thu gọn (prepare_magicbrush.py shrink); script tự
                             dựng ~/datasets/magicbrush_data bằng `prepare_magicbrush.py build`
    bundle_manifest.json     kích thước + sha256 của các file trên (kiểm tra tải đủ, không hỏng)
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
BUNDLE_FILES = ["ip2p_data.tar", "hf_home.tar"]          # bắt buộc
OPTIONAL_FILES = ["magicbrush_parquet.tar"]              # có trong manifest thì tải và kiểm tra luôn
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
    for name in BUNDLE_FILES + OPTIONAL_FILES:
        path = folder / name
        if not path.is_file():
            if name in OPTIONAL_FILES:
                continue
            sys.exit(f"Không thấy {path}")
        print(f"[hash] {name}")
        entries[name] = {"size": path.stat().st_size, "sha256": sha256(path)}
    (folder / MANIFEST).write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"[ok] Ghi {folder / MANIFEST}")
    return entries


def find_bundle_files(folder):
    """gdown có thể tạo thêm thư mục con theo tên thư mục Drive, nên tìm đệ quy."""
    found = {}
    for name in BUNDLE_FILES + OPTIONAL_FILES + [MANIFEST]:
        hits = sorted(folder.rglob(name)) if folder.exists() else []
        if hits:
            found[name] = hits[0]
    return found


def bad_files(found, manifest, skip_hash=False):
    """Tên các file thiếu hoặc sai kích thước / sha256 so với manifest (mọi file manifest liệt kê)."""
    missing = [n for n in BUNDLE_FILES if n not in manifest]
    if missing:
        sys.exit(f"{MANIFEST} thiếu mục bắt buộc {missing}: bundle trên Drive chưa đúng.")
    bad = []
    for name, expect in manifest.items():
        path = found.get(name)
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
    total = sum(e["size"] for e in manifest.values())
    to_download = sum(e["size"] for n, e in manifest.items() if n not in already)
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
    if MANIFEST in found:
        manifest = json.loads(found[MANIFEST].read_text(encoding="utf-8"))
        if set(manifest) <= set(found) and not bad_files(found, manifest, skip_hash):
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


def check_split(split_manifest):
    """Split do prepare_data.py tạo: không ảnh nguồn nào xuất hiện ở hai split (không rò rỉ)."""
    m = json.loads(split_manifest.read_text(encoding="utf-8"))
    hashes, groups = m["source_image_hashes"], {}
    for name, ids in m["indices"].items():
        groups[name] = {hashes[i] for i in ids}
    names = list(groups)
    leaks = [(a, b) for k, a in enumerate(names) for b in names[k + 1:] if groups[a] & groups[b]]
    if leaks:
        sys.exit(f"Split rò rỉ ảnh nguồn giữa {leaks}. Tạo lại ip2p_data bằng prepare_data.py.")
    print(f"[ok] Split seed {m['seed']}, không rò rỉ ảnh nguồn: {m['counts']}")


def build_magicbrush(tar_path, datasets_dir):
    """Giải nén parquet MagicBrush đã thu gọn rồi dựng DatasetDict giống ip2p_data (cần `datasets`)."""
    parquet_dir, data_dir = datasets_dir / "magicbrush_parquet", datasets_dir / "magicbrush_data"
    extract(tar_path, datasets_dir, parquet_dir)
    if not (data_dir / "split_manifest.json").exists():
        if data_dir.exists():
            shutil.rmtree(data_dir)  # lần dựng trước bị ngắt giữa chừng
        try:
            import prepare_magicbrush
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import prepare_magicbrush
        try:
            print(f"[build] {parquet_dir} -> {data_dir}")
            prepare_magicbrush.build(parquet_dir, data_dir)
        except ImportError as exc:
            print(f"[warn] Chưa dựng được MagicBrush ({exc}). Cài requirements.txt rồi chạy:\n"
                  f"  python {Path(__file__).resolve().parent / 'prepare_magicbrush.py'} build "
                  f"--parquet {parquet_dir} --output {data_dir}")
            return
    check_split(data_dir / "split_manifest.json")


def check_offline_cache(hf_home):
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[warn] Chưa cài huggingface_hub; bỏ qua kiểm tra cache (cài requirements.txt rồi chạy lại).")
        return {}
    # Truyền cache_dir tường minh: huggingface_hub chỉ đọc HF_HOME lúc được import, mà `datasets`
    # (bước dựng MagicBrush) có thể đã import nó trước với HF_HOME mặc định.
    cache_dir = hf_home / "hub"
    paths = {}
    for repo in HF_REPOS:
        try:
            paths[repo] = Path(snapshot_download(repo, local_files_only=True, cache_dir=str(cache_dir)))
        except Exception as exc:  # LocalEntryNotFoundError, v.v.
            found = sorted(p.name for p in cache_dir.glob("models--*")) if cache_dir.is_dir() else "không có thư mục"
            sys.exit(f"Cache không có {repo} ({type(exc).__name__}) trong {cache_dir}: thấy {found}. "
                     "Nếu thư mục trống, xoá nó rồi chạy lại để giải nén hf_home.tar.")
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
    if version >= (2, 15):
        sys.exit(f"torch {torch.__version__} >= 2.15: diffusers 0.35.1 không import được "
                 "(thiếu torch._dynamo.utils.NP_SUPPORTED_MODULES). Dùng torch 2.6–2.14.")
    print(f"[ok] torch {torch.__version__}: nạp được CLIP dạng .bin và tương thích diffusers 0.35.1")


def main(argv=None):
    args = parse_args(argv)
    if args.write_manifest:
        write_manifest(args.write_manifest.expanduser().resolve())
        return
    root = args.root.expanduser().resolve()
    dl = (args.download_dir or root / "a2_bundle").expanduser().resolve()
    datasets_dir, hf_home = root / "datasets", root / "hf_home"
    data_dir = datasets_dir / "ip2p_data"
    # Đặt sớm, trước khi bất kỳ thư viện Hugging Face nào được import trong tiến trình này.
    os.environ.update(HF_HOME=str(hf_home), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    existing = find_bundle_files(dl)
    if MANIFEST in existing:
        manifest = json.loads(existing[MANIFEST].read_text(encoding="utf-8"))
        check_disk(root, manifest, existing, args.delete_tars)
    files = download(args.url, dl, args.skip_hash)
    extract(files["ip2p_data.tar"], datasets_dir, data_dir)
    extract(files["hf_home.tar"], root, hf_home)
    check_split(data_dir / "split_manifest.json")

    if "magicbrush_parquet.tar" in files:
        build_magicbrush(files["magicbrush_parquet.tar"], datasets_dir)

    paths = check_offline_cache(hf_home)
    check_torch_for_clip(paths.get(CLIP_REPO))

    if args.delete_tars:
        shutil.rmtree(dl)
        print(f"[clean] Đã xoá {dl}")

    print("\nXong. Trước khi chạy code A2 (shell hoặc ~/.bashrc):")
    print(f'  export HF_HOME="{hf_home}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1')
    print(f"Sau đó mở {A2_DIR / 'A2_Server.ipynb'} (DATA = {data_dir}).")


if __name__ == "__main__":
    main()
