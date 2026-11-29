# A2 trên server

Server không vào được Hugging Face nhưng cài được gói từ PyPI. Mọi thứ cần để train và đánh giá được đóng gói sẵn trên Google Drive, tải về bằng gdown.

## 1. Bundle trên Drive

Thư mục `Exercises/server_bundle/` (share *Anyone with the link*, Viewer):

| File | Nội dung | Kích thước |
|---|---|---|
| `ip2p_data.tar` | `fusing/instructpix2pix-1000-samples`, chia 800/100/100 theo ảnh gốc bằng `prepare_data.py` (seed 42) | 0,42 GB |
| `hf_home.tar` | Cache Hugging Face: `timbrooks/instruct-pix2pix` (một bản `.safetensors` fp32 cho mỗi thành phần: unet, vae, text_encoder, safety_checker, cùng tokenizer, scheduler, feature_extractor) và `openai/clip-vit-base-patch32` (chỉ có `pytorch_model.bin`) | 6,1 GB |
| `magicbrush_parquet.tar` | MagicBrush (`osunlp/MagicBrush`, CC BY 4.0) đã thu gọn: bỏ mask, ảnh cạnh dài 512 px JPEG chất lượng 95, split chính thức 8.807/528/1.053 | xem manifest |
| `bundle_manifest.json` | Kích thước và sha256 của các file trên | |

## 2. Tải và giải nén

Trong repo đã clone trên server:

```bash
pip install gdown
python A2/instructpix2pix/fetch_server_bundle.py --url "<link thư mục server_bundle>"
```

Script tải về `~/a2_bundle`, so kích thước và sha256 với manifest, giải nén vào `~/datasets/ip2p_data` và `~/hf_home`. Nếu bundle có `magicbrush_parquet.tar`, script giải nén nó rồi dựng `~/datasets/magicbrush_data` (cùng định dạng với `ip2p_data`) bằng `prepare_magicbrush.py build`; bước này cần `datasets` nên hãy cài `requirements.txt` trước, nếu chưa có thì script in lệnh để chạy tay. Sau đó script kiểm tra:
- split không có ảnh gốc nào nằm ở hai split;
- cache offline có đủ hai repo;
- torch nằm trong khoảng **2.6 ≤ torch < 2.15**: dưới 2.6 thì Transformers 4.57 không nạp CLIP dạng `.bin`, từ 2.15 thì `diffusers==0.35.1` không import được.

Cần khoảng 13 GB trống cho bước này (thêm `--delete-tars` để xóa file tải về sau khi giải nén). Chạy lại an toàn: file đúng manifest và thư mục đã giải nén được bỏ qua.

**Khi gdown báo lỗi quota** ("Too many users have viewed or downloaded this file"): script xóa file hỏng và in hướng dẫn. Tải riêng từng file bằng `gdown --fuzzy "<link file>" -O ~/a2_bundle/` rồi chạy lại script.

## 3. Môi trường và chạy

```bash
cd SDH_HK261_CO5085/A2/instructpix2pix
python -m pip install -r requirements.txt     # giữ torch sẵn có của server
python -m unittest discover -s tests
```

Mở `A2/A2_Server.ipynb` và chạy từ trên xuống. Notebook tự đặt `HF_HOME=~/hf_home` và các biến `*_OFFLINE` trước khi import thư viện. Dung lượng cho một lần chạy 10.000 bước: khoảng 20 GB checkpoint đầy đủ (giữ 2 bản), 15 GB snapshot U-Net, 5 GB mô hình cuối, vài GB ảnh đánh giá. Nếu phiên bị ngắt, chạy lại các cell cấu hình và cell train là tiếp tục từ checkpoint gần nhất.

## 4. Tạo lại bundle

Trên máy có mạng Hugging Face:

1. `python prepare_data.py --output ip2p_data` với `datasets==3.6.0`.
2. Tải cache model:
   ```python
   from huggingface_hub import snapshot_download
   snapshot_download('timbrooks/instruct-pix2pix', cache_dir='hf_home/hub',
                     allow_patterns=['*.json', '*.txt', '*/*.safetensors'], ignore_patterns=['*fp16*'])
   snapshot_download('openai/clip-vit-base-patch32', cache_dir='hf_home/hub',
                     allow_patterns=['*.json', '*.txt', '*.safetensors', '*.bin'])
   ```
   `*/*.safetensors` bỏ file gốc 7,7 GB ở thư mục gốc repo, `ignore_patterns` bỏ các bản fp16 trùng.
3. `tar -cf ip2p_data.tar ip2p_data` và `tar -cf hf_home.tar hf_home`, chép vào thư mục bundle.
3b. MagicBrush (tuỳ chọn): tải `osunlp/MagicBrush` (`snapshot_download(..., repo_type='dataset')`, khoảng 30 GB), chạy `python prepare_magicbrush.py shrink --raw <thư mục tải> --output magicbrush_parquet` (chỉ cần pyarrow và Pillow), rồi `tar -cf magicbrush_parquet.tar magicbrush_parquet`.
4. `python fetch_server_bundle.py --write-manifest <thư mục bundle>` để sinh `bundle_manifest.json`.
