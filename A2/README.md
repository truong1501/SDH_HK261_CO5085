# A2: InstructPix2Pix, chỉnh sửa ảnh theo câu lệnh

Paper: Tim Brooks, Aleksander Holynski, Alexei A. Efros. **InstructPix2Pix: Learning to Follow Image Editing Instructions**, CVPR 2023. [arXiv](https://arxiv.org/abs/2211.09800) · [code tác giả](https://github.com/timothybrooks/instruct-pix2pix).

Câu hỏi của nhóm: lấy checkpoint `timbrooks/instruct-pix2pix` fine-tune tiếp trên một tập nhỏ thì chất lượng chỉnh sửa thay đổi thế nào theo số bước train? Phần chính dùng `fusing/instructpix2pix-1000-samples` (800/100/100, cùng nguồn dữ liệu tổng hợp với paper); phần mở rộng lặp lại quy trình trên MagicBrush (ảnh thật, lệnh do người viết).

Báo cáo A2.2: [`reports/A2.2_Report.pdf`](../reports/A2.2_Report.pdf) · Video demo: [thư mục Google Drive](https://drive.google.com/drive/folders/1XC5rPfI-knL9KTuuWsE1Pk0rgLol5A2X?usp=drive_link)

## Cấu trúc thư mục

| Đường dẫn | Dùng để |
|---|---|
| **`A2_Server.ipynb`** | **Notebook chính** trên server GPU: pilot → train dài có lưu U-Net theo mốc → chọn mốc trên validation → test một lần → đường đánh đổi guidance → ví dụ định tính → xuất kết quả |
| `A2_Colab_InstructPix2Pix.ipynb` | Bản chạy trên Colab A100 (train 2.000 bước), giữ làm phương án dự phòng |
| `instructpix2pix/` | Code: `prepare_data.py` (chia theo ảnh gốc), `train_instruct_pix2pix.py` (Diffusers v0.35.1, có chỉnh sửa), `compare.py` (đánh giá), `fetch_server_bundle.py` (tải bundle từ Drive), `tests/` |
| `docs/` | [`SERVER.md`](docs/SERVER.md) (chạy trên server), [`A2.1_Plan.md`](docs/A2.1_Plan.md) (kế hoạch A2.1) |
| `figures/paper/` | Hình trích từ paper, dùng trong kế hoạch và báo cáo |
| `papers/` | PDF paper (không commit) |
| `runs/`, `exports/` | Checkpoint, snapshot, kết quả đánh giá (gitignore); `exports/` chứa zip kết quả nhỏ |

## Chạy trên server

Server không vào được Hugging Face nhưng cài được gói từ PyPI. Dữ liệu và model được đóng gói sẵn trên Google Drive (thư mục `Exercises/server_bundle`):

```bash
pip install gdown
python A2/instructpix2pix/fetch_server_bundle.py --url "<link thư mục server_bundle>"
```

Script kiểm tra kích thước và sha256, giải nén vào `~/datasets/ip2p_data` và `~/hf_home`, kiểm tra split không rò rỉ, cache offline đủ và phiên bản torch (2.6 ≤ torch < 2.15). Sau đó mở `A2/A2_Server.ipynb` và chạy từ trên xuống. Chi tiết và cách tạo lại bundle: [docs/SERVER.md](docs/SERVER.md).

## Thiết kế thí nghiệm

- **Train:** chỉ U-Net được cập nhật; VAE và text encoder đóng băng; giữ lớp vào 8 kênh đã học. 256×256, effective batch 16 (4 × accumulation 4), AdamW LR 1e-5 hằng số, conditioning dropout 0,05, bf16, gradient checkpointing, seed 42. Không lật ảnh vì câu lệnh có thể nói trái/phải.
- **Mốc:** `--snapshot_steps` lưu riêng U-Net (bf16) ở các bước 250 … 20.000 (run chính 20k bước, run lặp 10k bước để đo nhiễu giữa các lần chạy); checkpoint đầy đủ chỉ giữ hai bản để resume.
- **Chọn mốc:** sàng lọc mọi mốc trên 20 ảnh validation, chấm lại hai mốc tốt nhất và pretrained trên đủ 100 ảnh. Test chạy một lần cho pretrained và mốc đã chọn.
- **Metric** (`compare.py`): CLIP ảnh sinh vs ảnh đích, MAE pixel, CLIP độ giống ảnh gốc, CLIP độ đồng hướng với ảnh đích (thay cho hướng caption của paper vì tập dữ liệu không có caption), số ảnh bị safety checker đánh dấu. Phân tích theo cặp với bootstrap 95%, kèm phân tích độ nhạy bỏ ảnh bị đánh dấu.
- **Ngoài metric:** đường đánh đổi theo image guidance (như Hình 8 của paper) và ví dụ định tính. Hình trong báo cáo tạo lại bằng `instructpix2pix/make_report_figures.py` từ các zip trong `exports/`.

## Kiểm chứng cục bộ

`python -m unittest discover -s tests` trong `instructpix2pix/` (10 test, chạy CPU): split theo nhóm không rò rỉ; giữ conv 8 kênh; lưu và nạp lại snapshot U-Net bf16; ba điểm CLIP; tải bundle (kiểm tra manifest, file hỏng, chạy lại, split rò rỉ).

## Giấy phép và trích dẫn

`instructpix2pix/train_instruct_pix2pix.py` lấy từ [Diffusers v0.35.1](https://github.com/huggingface/diffusers/blob/v0.35.1/examples/instruct_pix2pix/train_instruct_pix2pix.py) (Apache-2.0); thay đổi cục bộ: giữ U-Net 8 kênh, đọc `DatasetDict` từ `save_to_disk` và chỉ dùng split train, lưu snapshot U-Net theo mốc. Dữ liệu: [fusing/instructpix2pix-1000-samples](https://huggingface.co/datasets/fusing/instructpix2pix-1000-samples).

Lượt chạy thử đầu tiên trên Colab (2.000 bước) được ghi trong [REPORT.md](REPORT.md) và `report_assets/`.

## Hỗ trợ AI

Nhóm dùng AI để hỗ trợ chọn hướng làm, dựng khung code và tổng hợp báo cáo; nhóm chỉnh sửa, chạy thí nghiệm và chịu trách nhiệm kiểm chứng kết quả.
