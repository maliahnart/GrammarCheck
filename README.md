# Hệ thống phát hiện và tự động sửa lỗi chính tả, ngữ pháp tiếng Việt

Đồ án NLP: so sánh bốn cấu hình sửa lỗi tiếng Việt với một lớp **bảo toàn văn phong** dùng chung.

| # | Mô hình | Ý tưởng |
|---|---|---|
| 1 | **ML Baseline** | TF-IDF n-gram ký tự + Logistic Regression phát hiện token lỗi → từ điển + edit distance + bảng nhầm lẫn s/x, ch/tr, d/gi/r sinh ứng viên → bigram LM + beam search chọn từ hợp ngữ cảnh; quy tắc ngữ pháp, viết hoa, dấu câu |
| 2 | **BiLSTM + Attention** | Seq2Seq cấp ký tự (BiLSTM encoder 2 lớp, LSTM decoder, Luong attention), PyTorch, tự huấn luyện |
| 3 | **Pre-trained Transformer** | Checkpoint đã fine-tune `nrl-ai/vn-spell-correction-base` (ViT5-base), chỉ inference |
| 4 | **Hybrid** | ViT5 kết hợp luật viết tắt, viết hoa, ngữ pháp và chuẩn hóa của ML |
| + | **Lớp bảo toàn văn phong** | Căn chỉnh câu gốc ↔ câu sửa, xét riêng từng phép sửa: giữ từ biểu cảm/emoticon, không thêm/xoá từ tuỳ tiện, kiểm tra thay từ hợp lệ bằng LM; phép sửa đáng ngờ → chuyển thành gợi ý |

## Chạy thử ngay sau khi clone

Chạy các lệnh từ thư mục chứa `README.md` và `requirements-api.txt`. Cần **Python 3.11** 64 bit. Môi trường đã thử là Python 3.11.9 trên macOS Apple Silicon. Có thể chạy trên CPU. Chỉ nạp checkpoint từ bản mã nguồn đáng tin cậy.

### macOS và Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-api.txt
python -m pip check
python scripts/run_api.py
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/run_api.py
```

Giữ cửa sổ máy chủ mở. Truy cập [giao diện web](http://127.0.0.1:8000/) và chọn **ML** để thử trước. [Trang trạng thái](http://127.0.0.1:8000/health) chỉ xác nhận máy chủ hoạt động. Để kiểm tra cả mô hình, mở [Swagger](http://127.0.0.1:8000/docs), chọn `POST /v1/check` → **Try it out**, dán JSON sau và chọn **Execute**.

```json
{"text":"Tôi đã đã học ở VNU.","model":"ml","mode":"document"}
```

Khi thành công, API trả mã 200, trường `output` chứa câu đã xử lý và `edits` liệt kê các đề xuất. Nhấn Ctrl+C để dừng. Nếu cổng 8000 bận, dùng `python scripts/run_api.py --port 8001` rồi đổi cổng trong địa chỉ truy cập.

### Mô hình và thiết bị

- ML và BiLSTM dùng checkpoint trong `models/`. Không cần huấn luyện hoặc tạo dữ liệu để chạy ứng dụng.
- Hybrid và Transformer cần ViT5. Khi dùng lần đầu, máy chủ cần mạng để tải khoảng 0,9 GB từ Hugging Face. Có thể tải trước bằng `python src/inference.py --model hybrid "Tôi đi hoc."`. Nếu chưa tải được, chọn ML trong ứng dụng.
- Flutter mặc định dùng Hybrid. Điện thoại cần kết nối tới API. Xem [hướng dẫn extension, iPhone và Android](docs/MULTIPLATFORM.md) để chọn địa chỉ và cấu hình ký ứng dụng.
- Để chạy giao diện Gradio riêng, dùng `python app.py` và mở [cổng 7860](http://127.0.0.1:7860).

### Kiểm thử

Mở terminal thứ hai tại thư mục gốc và kích hoạt lại môi trường. Trên Windows có thể thay `python` bằng `.\.venv\Scripts\python.exe`.

```bash
python -m pytest tests -q
python scripts/evaluate_all.py --models ml --sets test_real --skip-latency
```

Lệnh thứ hai dùng dữ liệu có sẵn và tạo kết quả trong `outputs/` trên máy. Các bước dưới đây dành cho người muốn nghiên cứu hoặc huấn luyện lại.

## Cấu trúc

```text
configs/config.yaml          cấu hình dữ liệu, siêu tham số
data/                        train/val/test.jsonl (giả lập), test_vsec.jsonl, test_real.jsonl (thủ công)
src/vn_text.py               tiện ích tiếng Việt (tách token, bỏ dấu, viết tắt, từ cảm thán)
src/generate_noise.py        sinh lỗi có kiểm soát
src/prepare_data.py          lọc câu sạch, chia tập chống rò rỉ, sinh dữ liệu
src/baseline_ml.py           Mô hình 1
src/bilstm_attention.py      Mô hình 2
src/pretrained_model.py      Mô hình 3
src/preservation.py          lớp hạn chế sửa quá mức / bảo toàn văn phong
src/evaluate.py              các chỉ số đánh giá
src/inference.py             API + CLI suy luận thống nhất
scripts/train_ml.py, train_bilstm.py, select_transformer.py, tune_preservation.py,
        evaluate_all.py, make_figures.py
app.py                       giao diện Gradio
tests/test_pipeline.py       kiểm thử
outputs/                     kết quả, biểu đồ và log sinh cục bộ
tier1/, tests/test_tier1.py, data/Viet74K.txt   phiên bản rule-based trước đó (không thuộc pipeline này)
```

## Tạo lại dữ liệu và huấn luyện (tùy chọn)

Bản mã nguồn có các tập JSONL đã xử lý, corpus, từ điển và checkpoint ML, BiLSTM, CBOW. Dữ liệu thô, bộ kiểm thử VSEC và phiếu duyệt mạng xã hội cần được chuẩn bị riêng. Ứng dụng không phụ thuộc vào kết quả các lần chạy trước. Các thí nghiệm cần phiếu ViLexNorm hoặc tệp xác nhận của những lần chạy trước yêu cầu dữ liệu riêng.

Các bước bên dưới dùng Bash và có thể ghi đè dữ liệu, checkpoint của bản sao đang chạy. Nếu chỉ cần ứng dụng, dừng ở phần chạy thử. Nếu muốn chạy lại từ đầu, dùng bản sao riêng.

```bash
mkdir -p outputs/metrics outputs/run_logs
# 1. Tải dữ liệu thô (~165 MB)
mkdir -p data/raw
curl -L -o data/raw/nrl_train.jsonl https://huggingface.co/datasets/nrl-ai/vn-spell-correction-train/resolve/main/train.jsonl
curl -L -o data/raw/nrl_val.jsonl https://huggingface.co/datasets/nrl-ai/vn-spell-correction-train/resolve/main/val.jsonl
curl -L -o data/raw/vsec.parquet https://huggingface.co/datasets/nguyenthanhasia/vsec-vietnamese-spell-correction/resolve/main/data/train-00000-of-00001.parquet

# 2. Chuẩn bị dữ liệu (≈1 phút)
python src/prepare_data.py

# 3. Huấn luyện ML Baseline (≈5 phút CPU) -> models/ml_baseline.pkl, models/vocab.txt
python scripts/train_ml.py

# 4. Huấn luyện BiLSTM + Attention (≈45 phút trên RTX 4050; thử nhanh: --epochs 1 --limit 5000)
python scripts/train_bilstm.py

# 5. (Tuỳ chọn) So sánh 2 checkpoint Transformer, tinh chỉnh lớp bảo toàn trên Val
python scripts/select_transformer.py
python scripts/tune_preservation.py

# 6. Đánh giá 4 cấu hình trên cùng các tập Test + đo latency, kích thước
python scripts/evaluate_all.py

# 7. Vẽ biểu đồ
# Kiểm tra kết quả trong outputs/metrics trước khi vẽ
python scripts/make_figures.py

# 8. Kiểm thử (RUN_TRANSFORMER=1 để kiểm thử cả Transformer)
python -m pytest tests -q

# 9. Demo: mở http://127.0.0.1:7860
python app.py
```

Các tệp chưa được theo dõi trong `outputs/` được Git bỏ qua. Khi đánh giá lại, chúng có thể nằm cạnh các tệp cũ đã được theo dõi. Hãy kiểm tra `git status` trước khi commit.

## Dùng từ dòng lệnh

```bash
python src/inference.py --model transformer "hôm nay e đi hoc có vui không, hihi"
python src/inference.py --model ml --no-abbrev "ko bít nữa, để mik hỏi lại đã"
python src/inference.py --model bilstm --no-preserve "Tuy trời mưa nhưng nên tôi vẫn đi học."
```

## Nguồn dữ liệu & mô hình

- Từ điển [Viet74K](https://github.com/duyet/vietnamese-wordlist) của Duyet (GPL-2.0).

- Câu sạch: phía `target` của [nrl-ai/vn-spell-correction-train](https://huggingface.co/datasets/nrl-ai/vn-spell-correction-train) (CC-BY-SA-4.0; gốc từ Wikipedia tiếng Việt và tin tức).
- Lỗi thật: [VSEC](https://arxiv.org/abs/2111.00640), bản trên HF `nguyenthanhasia/vsec-vietnamese-spell-correction` (giấy phép gốc CC-BY-NC-ND-4.0) — chỉ dùng để đánh giá, không chỉnh sửa / phân phối lại.
- Transformer: [nrl-ai/vn-spell-correction-base](https://huggingface.co/nrl-ai/vn-spell-correction-base) (Apache-2.0). Ứng viên đã thử: [bmd1905/vietnamese-correction-v2](https://huggingface.co/bmd1905/vietnamese-correction-v2) (Apache-2.0).
