# Báo cáo kỹ thuật GrammarCheck (Cập nhật toàn diện)

- **Môi trường thống nhất:** `Windows-10-10.0.26300-SP0`, Python `3.10.11`, PyTorch `2.14.1+cu126`, GPU `NVIDIA GeForce RTX 4050 Laptop GPU`, scikit-learn `1.7.2`, Transformers `5.20.2`
- **Checkpoint ML thống nhất (SHA-256):** `34d7d6396506fb879162614556f32f05e9a7e46bbcfaed42e02fc884911180ab`
- **CBOW train-only (SHA-256):** `f5154ac536b33e81a18999d5f313153190ed4f7ceb393a8d4abcf5be21d9008f`
- **ViT5 commit:** `ba1e57fc3bacdfb22bfa20b19db7182a6d1b0b6b`

## 1. Kết quả tổng hợp KB1 (4 mô hình sau lớp bảo toàn trên 5 tập)

| Tập | Mô hình | CER ↓ | WER ↓ | Exact Match ↑ | F0.5 ↑ | Giữ câu đúng ↑ |
|---|---|---:|---:|---:|---:|---:|
| Giả lập (1.653) | Không sửa | 4,77% | 15,51% | 17,48% | — | 100,00% |
| Giả lập (1.653) | ML (đề xuất) | 1,45% | 4,04% | 51,60% | 71,11% | 79,58% |
| Giả lập (1.653) | BiLSTM | 1,11% | 3,58% | 56,87% | 76,87% | 92,73% |
| Giả lập (1.653) | ViT5 | 1,60% | 4,11% | 47,97% | 73,61% | 93,08% |
| Giả lập (1.653) | Hybrid (ViT5+ML) | 1,09% | 3,11% | 60,38% | 78,68% | 88,58% |
| VSEC (1.000) | Không sửa | 0,91% | 3,04% | 20,00% | — | 100,00% |
| VSEC (1.000) | ML (đề xuất) | 0,71% | 1,91% | 55,60% | 63,94% | 84,50% |
| VSEC (1.000) | BiLSTM | 1,42% | 4,16% | 27,00% | 33,11% | 64,00% |
| VSEC (1.000) | ViT5 | 0,56% | 1,35% | 65,40% | 77,01% | 94,50% |
| VSEC (1.000) | Hybrid (ViT5+ML) | 0,58% | 1,45% | 64,20% | 75,45% | 92,50% |
| Thủ công (95) | Không sửa | 4,79% | 9,11% | 42,11% | — | 100,00% |
| Thủ công (95) | ML (đề xuất) | 0,75% | 2,30% | 74,74% | 79,91% | 80,00% |
| Thủ công (95) | BiLSTM | 2,51% | 5,37% | 55,79% | 57,51% | 87,50% |
| Thủ công (95) | ViT5 | 2,88% | 5,62% | 48,42% | 48,15% | 95,00% |
| Thủ công (95) | Hybrid (ViT5+ML) | 1,41% | 2,90% | 72,63% | 75,40% | 95,00% |
| Độc lập lỗi thật (200) | Không sửa | 4,39% | 9,08% | 13,50% | — | 100,00% |
| Độc lập lỗi thật (200) | ML (đề xuất) | 0,67% | 2,12% | 75,00% | 85,90% | 88,89% |
| Độc lập lỗi thật (200) | BiLSTM | 2,21% | 4,16% | 49,00% | 75,90% | 96,30% |
| Độc lập lỗi thật (200) | ViT5 | 3,34% | 6,28% | 40,50% | 59,26% | 100,00% |
| Độc lập lỗi thật (200) | Hybrid (ViT5+ML) | 0,95% | 2,01% | 80,50% | 89,26% | 100,00% |
| Câu đúng khó (100) | Không sửa | 0,00% | 0,00% | 100,00% | — | 100,00% |
| Câu đúng khó (100) | ML (đề xuất) | 0,89% | 2,97% | 69,00% | 0,00% | 69,00% |
| Câu đúng khó (100) | BiLSTM | 0,25% | 0,89% | 88,00% | 0,00% | 88,00% |
| Câu đúng khó (100) | ViT5 | 0,15% | 0,47% | 93,00% | 0,00% | 93,00% |
| Câu đúng khó (100) | Hybrid (ViT5+ML) | 0,19% | 0,65% | 91,00% | 0,00% | 91,00% |

## 2. Bootstrap ghép cặp trên 5 tập (gồm VSEC)

| Tập | A − B | Δ EM (pp) [95% CI] | Δ WER (pp) [95% CI] | Chỉ A / Chỉ B |
|---|---|---:|---:|---:|
| test | bilstm - ml | +5,26 [+2,78; +7,74] | −0,46 [−0,70; −0,22] | 260/173 |
| test | transformer - ml | −3,63 [−6,35; −0,91] | +0,07 [−0,20; +0,35] | 242/302 |
| test | hybrid - ml | +8,77 [+6,35; +11,19] | −0,93 [−1,18; −0,68] | 286/141 |
| test | hybrid - transformer | +12,40 [+10,47; +14,34] | −1,00 [−1,14; −0,86] | 246/41 |
| test | hybrid - bilstm | +3,51 [+0,85; +6,17] | −0,46 [−0,71; −0,22] | 282/224 |
| test_vsec | bilstm - ml | −28,60 [−31,80; −25,40] | +2,25 [+2,07; +2,44] | 36/322 |
| test_vsec | transformer - ml | +9,80 [+6,80; +12,70] | −0,56 [−0,70; −0,41] | 164/66 |
| test_vsec | hybrid - ml | +8,60 [+5,70; +11,40] | −0,47 [−0,61; −0,32] | 152/66 |
| test_vsec | hybrid - transformer | −1,20 [−1,90; −0,60] | +0,09 [+0,06; +0,13] | 0/12 |
| test_vsec | hybrid - bilstm | +37,20 [+34,00; +40,30] | −2,72 [−2,90; −2,54] | 383/11 |
| test_real | bilstm - ml | −18,95 [−30,53; −8,42] | +3,07 [+1,67; +4,64] | 8/26 |
| test_real | transformer - ml | −26,32 [−37,89; −14,74] | +3,32 [+2,06; +4,58] | 7/32 |
| test_real | hybrid - ml | −2,11 [−12,63; +8,42] | +0,60 [−0,42; +1,67] | 11/13 |
| test_real | hybrid - transformer | +24,21 [+15,79; +33,68] | −2,73 [−3,72; −1,85] | 23/0 |
| test_real | hybrid - bilstm | +16,84 [+6,32; +27,37] | −2,47 [−3,82; −1,28] | 22/6 |
| test_independent_real | bilstm - ml | −26,00 [−34,00; −18,00] | +2,04 [+1,38; +2,72] | 17/69 |
| test_independent_real | transformer - ml | −34,50 [−42,50; −26,50] | +4,16 [+3,30; +5,05] | 12/81 |
| test_independent_real | hybrid - ml | +5,50 [+0,00; +11,00] | −0,12 [−0,67; +0,44] | 21/10 |
| test_independent_real | hybrid - transformer | +40,00 [+33,00; +47,00] | −4,28 [−4,96; −3,61] | 80/0 |
| test_independent_real | hybrid - bilstm | +31,50 [+24,00; +39,00] | −2,15 [−2,77; −1,56] | 72/9 |
| test_hard_clean | bilstm - ml | +19,00 [+10,00; +28,00] | −2,08 [−2,96; −1,22] | 22/3 |
| test_hard_clean | transformer - ml | +24,00 [+15,00; +33,00] | −2,49 [−3,57; −1,48] | 25/1 |
| test_hard_clean | hybrid - ml | +22,00 [+13,00; +31,00] | −2,31 [−3,42; −1,30] | 24/2 |
| test_hard_clean | hybrid - transformer | −2,00 [−5,00; +0,00] | +0,18 [+0,00; +0,47] | 0/2 |
| test_hard_clean | hybrid - bilstm | +3,00 [−3,00; +9,00] | −0,24 [−0,83; +0,30] | 7/4 |

## 3. Trước vs Sau sửa lỗi VNU

| Đầu vào | ML trước sửa | ML sau sửa | Hybrid sau sửa |
|---|---|---|---|
| Calhoun đã đổi tdên VNU thành Học viện Khoa học Tự nhiên năm 2007 | Calhoun đã đổi tên NỮ thành Học viện Khoa học Tự nhiên năm 2007 | Calhoun đã đổi tên VNU thành Học viện Khoa học Tự nhiên năm 2007 | Calhoun đã đổi tên VNU thành Học viện Khoa học Tự nhiên năm 2007 |
| Sinh viên VNU tham gia cuộc thi nghiên cứu khoa học cấp bộ năm 2026. | Sinh viên NỮ tham gia cuộc thi nghiên cứu khoa học cấp bộ năm 2026. | Sinh viên VNU tham gia cuộc thi nghiên cứu khoa học cấp bộ năm 2026. | Sinh viên VNU tham gia cuộc thi nghiên cứu khoa học cấp bộ năm 2026. |
| Tài liệu kỹ thuật ghi chú trạng thái cập nhật là TBA trước ngày 15/12. | Tài liệu kỹ thuật ghi chú trạng thái cập nhật là BÀ trước ngày 15/12. | Tài liệu kỹ thuật ghi chú trạng thái cập nhật là TBA trước ngày 15/12. | Tài liệu kỹ thuật ghi chú trạng thái cập nhật là TBA trước ngày 15 / 12. |
| Hệ thống NLP sử dụng API chuẩn REST qua giao thức HTTP và định dạng JSON. | Hệ thống NẠP sử dụng API chuẩn WEST qua giao thức HTTP và định dạng SƠN. | Hệ thống NLP sử dụng API chuẩn REST qua giao thức HTTP và định dạng JSON. | Hệ thống NLP sử dụng API chuẩn REST qua giao thức HTTP và định dạng JSON. |
| Nhà máy đạt chứng nhận chất lượng ISO-9001 và tiêu chuẩn an toàn ISO 27001. | Nhà máy đạt chứng nhận chất lượng ISO-9001 và tiêu chuẩn an toàn ISO 27001. | Nhà máy đạt chứng nhận chất lượng ISO-9001 và tiêu chuẩn an toàn ISO 27001. | Nhà máy đạt chứng nhận chất lượng ISO-9001 và tiêu chuẩn an toàn ISO 27001. |

## 4. Độ chính xác theo 6 nhóm lỗi ngữ pháp (test_independent_real)

| Nhóm lỗi ngữ pháp | ML | BiLSTM | ViT5 | Hybrid |
|---|---:|---:|---:|---:|
| dup_function_word | 80% | 80% | 0% | 90% |
| redundant_conjunction | 70% | 20% | 0% | 90% |
| wrong_conj_pair | 90% | 0% | 0% | 100% |
| redundant_plural_passive | 100% | 0% | 0% | 100% |
| punct_spacing | 80% | 0% | 0% | 90% |
| casing_sentence_punct | 70% | 80% | 0% | 70% |

## 5. Đối chứng Detector: Từ đơn lẻ vs Ngữ cảnh xung quanh & TF-IDF vs CBOW

| Chế độ | VSEC Tok F1 | VSEC Real-word Rec | VSEC OOV Rec | VSEC WER | Độc lập EM |
|---|---:|---:|---:|---:|---:|
| tfidf_only | 38,42% | 33,01% | 97,93% | 2,38% | 73,50% |
| cbow_only | 30,14% | 44,10% | 95,04% | 2,12% | 70,00% |
| tfidf_bigram | 65,06% | 66,43% | 94,63% | 1,98% | 70,50% |
| tfidf_bigram_cbow | 65,86% | 66,71% | 94,63% | 1,97% | 71,50% |

## 6. Phase 2 ngữ cảnh mở rộng (50 cặp tương phản = 100 câu, lưới ω ∈ [0..512])

| Phương pháp | ω đóng băng | Ranking Acc | Cặp đúng cả 2 | E2E Acc |
|---|---:|---:|---:|---:|
| Không ngữ cảnh | 0 | 50,00% | 0/50 | 8,00% |
| TF-IDF | 64 | 76,00% | 26/50 | 28,00% |
| CBOW | 16 | 85,00% | 35/50 | 6,00% |
| TF-IDF + CBOW | 256 | 88,00% | 38/50 | 6,00% |
