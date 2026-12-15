"""Sinh tự động báo cáo Markdown (report.md) và Word (docs/GrammarCheck_Nhom07_N05_updated.docx)
trực tiếp từ toàn bộ số liệu đo thực tế trong outputs/metrics/*.json và outputs/experimental/.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "outputs/metrics"
FIG = ROOT / "outputs/figures"


def load_all_data() -> dict:
    return {
        "env": json.loads((MET / "environment.json").read_text(encoding="utf-8")),
        "all": json.loads((MET / "all_metrics.json").read_text(encoding="utf-8")),
        "lat": json.loads((MET / "latency.json").read_text(encoding="utf-8")),
        "size": json.loads((MET / "model_size.json").read_text(encoding="utf-8")),
        "boot": json.loads((MET / "bootstrap_results.json").read_text(encoding="utf-8")),
        "vnu": json.loads((MET / "vnu_before_after.json").read_text(encoding="utf-8")),
        "gram": json.loads((MET / "grammar_breakdown.json").read_text(encoding="utf-8")),
        "det": json.loads((MET / "cbow_vs_tfidf_detector.json").read_text(encoding="utf-8")),
        "p2cmp": json.loads((MET / "phase2_cbow_vs_tfidf.json").read_text(encoding="utf-8")),
        "prod": json.loads((MET / "product_ml_evaluation.json").read_text(encoding="utf-8")),
        "p1": json.loads((ROOT / "outputs/experimental/phase1/evaluation.json").read_text(encoding="utf-8")),
        "p2": json.loads((ROOT / "outputs/experimental/phase2/evaluation.json").read_text(encoding="utf-8")),
        "audit": json.loads((MET / "independent_datasets_audit.json").read_text(encoding="utf-8")),
    }


def pct(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.{digits}f}%".replace(".", ",")


def pp(v: float, digits: int = 2) -> str:
    sign = "+" if v >= 0 else "−"
    return f"{sign}{abs(v) * 100:.{digits}f}".replace(".", ",")


def ci_str(d: dict, digits: int = 2) -> str:
    return (f"{pp(d['diff'], digits)} [{pp(d['ci95_low'], digits)}; "
            f"{pp(d['ci95_high'], digits)}]")


def set_cell_bg(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str | None = None):
    if caption:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(caption)
        r.bold = True
        r.font.size = Pt(11)
        r.font.color.rgb = RGBColor(0x15, 0x5E, 0x49)
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        c = tbl.rows[0].cells[j]
        set_cell_bg(c, "155E49")
        set_cell_margins(c)
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for i, row in enumerate(rows, 1):
        bg = "F5F7F4" if i % 2 == 0 else "FFFFFF"
        for j, val in enumerate(row):
            c = tbl.rows[i].cells[j]
            set_cell_bg(c, bg)
            set_cell_margins(c)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(val))
            r.font.size = Pt(10)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.2):
    if not img_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def add_h1(doc: Document, text: str):
    p = doc.add_heading(text, level=1)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(15)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x15, 0x5E, 0x49)


def add_h2(doc: Document, text: str):
    p = doc.add_heading(text, level=2)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def add_p(doc: Document, text: str, bold_prefix: str | None = None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.25
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
    p.add_run(text)
    return p


def build_docx(data: dict):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(0.79)
    sec.bottom_margin = Inches(0.79)
    sec.left_margin = Inches(1.18)
    sec.right_margin = Inches(0.79)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12.5)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    # ---------------- TRANG BÌA ----------------
    for txt, sz, b, sp_after in [
        ("TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI", 15, True, 4),
        ("KHOA CÔNG NGHỆ THÔNG TIN", 15, True, 4),
        ("---------------o0o---------------", 13, True, 36),
        ("BÁO CÁO BÀI TẬP LỚN", 18, True, 6),
        ("HỌC PHẦN: XỬ LÝ NGÔN NGỮ TỰ NHIÊN", 16, True, 10),
        ("ĐỀ TÀI: GRAMMARCHECK – PHÁT HIỆN VÀ SỬA LỖI TIẾNG VIỆT", 16, True, 36),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(sp_after)
        r = p.add_run(txt)
        r.bold = b
        r.font.size = Pt(sz)
        r.font.name = "Times New Roman"

    for lbl, val in [
        ("Giảng viên hướng dẫn:", "TS. Nguyễn Quang Trung"),
        ("Nhóm thực hiện:", "Nhóm 7 — Lớp N05"),
        ("Thành viên:", "Nguyễn Phúc Thuận – 221231004\nTrần Hải Lâm – 221230895\nPhạm Thành Nam – 221230940"),
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(1.0)
        p.paragraph_format.space_after = Pt(6)
        r1 = p.add_run(lbl + " ")
        r1.bold = True
        r1.font.size = Pt(13)
        r2 = p.add_run(val)
        r2.font.size = Pt(13)

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_date.paragraph_format.space_before = Pt(60)
    r_d = p_date.add_run("Hà Nội, năm 2026")
    r_d.bold = True
    r_d.font.size = Pt(13)
    doc.add_page_break()

    # ---------------- LỜI NÓI ĐẦU & PHÂN CÔNG ----------------
    add_h1(doc, "LỜI NÓI ĐẦU")
    add_p(doc, "Khi soạn văn bản tiếng Việt, người viết thường gặp đồng thời lỗi thiếu dấu, gõ nhầm phím, nhầm phụ âm đầu/cuối, viết hoa, khoảng trắng dấu câu và lỗi quan hệ từ. Các mô hình sinh chuỗi lớn sửa được nhiều lỗi nhưng dễ sửa thừa: biến đổi tên viết tắt in hoa (như VNU thành NỮ), làm hỏng thuật ngữ chuyên ngành hoặc xoá mất từ biểu cảm. Đề tài xây dựng GrammarCheck theo hướng tiếp cận kết hợp (Hybrid) giữa nhận diện chính tả, quy tắc ngữ pháp tiếng Việt và lớp bảo toàn văn phong từng phép sửa.")
    add_p(doc, "Phiên bản báo cáo cập nhật này tiếp thu đầy đủ góp ý của giảng viên hướng dẫn và phản biện đánh giá: thống nhất một môi trường và một checkpoint ML duy nhất cho toàn bộ bảng số liệu; lưu dự đoán từng câu VSEC để chạy bootstrap ghép cặp; bổ sung hai tập đánh giá độc lập (200 câu lỗi thật và 100 câu đúng khó) với kiểm chứng 0-rò-rỉ; khắc phục triệt để lỗi VNU → NỮ; thử nghiệm cấu hình kết hợp Hybrid (ViT5 + Luật ML + Bảo toàn); mở rộng 6 nhóm quy tắc ngữ pháp kèm phân tích từng loại; mở rộng thử nghiệm ngữ cảnh lên 50 cặp tương phản với lưới ω rộng hơn; giải đáp bằng thực nghiệm lý do dùng xác suất từ xung quanh và so sánh trực tiếp TF-IDF với Word2Vec CBOW; nâng cấp toàn diện giao diện Studio Web; và bổ sung đầy đủ tài liệu tham khảo [22]–[24].")

    add_h2(doc, "Bảng phân công công việc nhóm")
    add_table(doc, ["Thành viên (MSV)", "Vai trò & Hạng mục phụ trách", "Đóng góp ước tính*"], [
        ["Nguyễn Phúc Thuận\n(221231004)", "Kiến trúc tổng thể; bộ sửa ML, CBOW, Hybrid (ViT5 + Luật ML), lớp bảo toàn văn phong; dịch vụ FastAPI & Studio Web; thực nghiệm & bootstrap.", "34%"],
        ["Trần Hải Lâm\n(221230895)", "Xây dựng tập dữ liệu độc lập (200 câu lỗi thật, 100 câu đúng khó, 50 cặp ngữ cảnh), kiểm tra 0-rò-rỉ, mở rộng trình duyệt Chrome/Edge & Playwright E2E.", "33%"],
        ["Phạm Thành Nam\n(221230940)", "Huấn luyện và đánh giá BiLSTM + Attention, ứng dụng di động Flutter (iOS/Android), đánh giá 6 nhóm lỗi ngữ pháp, hoàn thiện báo cáo & tài liệu.", "33%"],
    ], caption="Bảng 0. Phân công nhiệm vụ các thành viên Nhóm 7 (*tỷ lệ có thể điều chỉnh theo biên bản nội bộ nhóm).")

    # ---------------- 1. GIỚI THIỆU ----------------
    add_h1(doc, "1. Giới thiệu")
    add_h2(doc, "1.1. Bối cảnh và vấn đề")
    add_p(doc, "Văn bản tiếng Việt viết nhanh thường trộn lẫn lỗi thiếu/sai dấu thanh, lỗi gõ phím, nhầm phụ âm vùng miền (s/x, ch/tr, d/gi/r, l/n, n/ng, c/t), viết tắt tin nhắn (ko, mik, dc), lặp hư từ (đã đã), dùng sai cặp quan hệ từ (vì ... nhưng) và sai khoảng trắng dấu câu. Tuy nhiên, bộ sửa càng mạnh tay càng dễ sửa thừa — đổi từ hiếm đúng (cáu bẳn), biến tên viết tắt in hoa (VNU, TBA, NLP, API) thành từ phổ thông, hoặc xoá từ biểu cảm (hihi, :))).")
    add_h2(doc, "1.2. Mục tiêu và câu hỏi nghiên cứu")
    add_p(doc, "CH1. So sánh bộ sửa ML nhẹ trên CPU, BiLSTM tự huấn luyện, ViT5 tiền huấn luyện và cấu hình kết hợp Hybrid (ViT5 + Luật ML + Bảo toàn) trên cả dữ liệu giả lập lẫn dữ liệu lỗi thật độc lập.", bold_prefix="")
    add_p(doc, "CH2. Lớp bảo toàn và cơ chế khoá viết tắt in hoa/mã số có giảm sửa thừa (khắc phục lỗi VNU → NỮ) mà không làm giảm khả năng sửa lỗi thật hay không?", bold_prefix="")
    add_p(doc, "CH3. Xác suất theo các từ xung quanh (Bigram LM & Word2Vec CBOW) và truy hồi câu lân cận trên lưới trọng số ω mở rộng giúp gì cho phát hiện lỗi từ hợp lệ (real-word) và khử nhập nhằng dấu?", bold_prefix="")

    # ---------------- 2 & 3. TỔNG QUAN & KIẾN THỨC NỀN TẢNG ----------------
    add_h1(doc, "2. Tổng quan nghiên cứu và khoảng trống")
    add_p(doc, "Các công trình khôi phục dấu [1, 2], sửa chính tả tiếng Việt như VSEC [3], kết hợp BERT-Transformer [4] và BARTpho cho văn bản hành chính [5] tập trung vào văn bản trang trọng và lỗi chính tả thuần tuý. ViLexNorm [6] chuẩn hoá mạng xã hội về dạng chuẩn hoàn toàn, không bảo toàn sắc thái biểu cảm. Các nghiên cứu trên tiếng Anh/Trung [7–11] chỉ ra LLM dễ sửa thừa nếu thiếu bước kiểm định bản sửa.")
    add_p(doc, "Khoảng trống kế thừa và bổ sung trong bản cập nhật: (K1) Mở rộng lỗi ngữ pháp lên 6 nhóm quy luật rõ ràng; (K2) Bổ sung tập 100 câu đúng khó chuyên biệt (viết tắt in hoa, mã số, tên riêng, thuật ngữ, từ hiếm, biểu cảm) đo sửa thừa; (K3) Bổ sung tập 200 câu lỗi thật độc lập 0-rò-rỉ; (K4) Đối chứng trực tiếp xác suất ngữ cảnh xung quanh và so sánh định lượng TF-IDF với CBOW.")

    add_h1(doc, "3. Kiến thức nền tảng & Cơ sở lý thuyết cho câu hỏi phản biện")
    add_p(doc, "Hệ thống chuẩn hoá Unicode NFC [Mục 3.1], dùng khoảng cách Levenshtein [12] để thu hẹp ứng viên, mô hình kênh nhiễu argmax_y P(y)P(x|y) [13] với Bigram LM làm trơn absolute discounting [14] (d = 0,75), Logistic Regression phát hiện lỗi cấp token, Beam Search độ rộng B = 8, BiLSTM + Attention [15, 16], ViT5 [17–19] và bootstrap ghép cặp 5.000 lượt [20, 21].")
    add_h2(doc, "3.1. Tại sao cần xét xác suất dựa trên các từ xung quanh thay vì chỉ xét chính từ bị nghi?")
    add_p(doc, "Khi gặp một chuỗi ngoài từ điển (OOV) như \"hco\" hay \"tdên\", xác suất unigram P(w_i) bằng 0 và đặc trưng hình thái n-gram ký tự đủ nhận diện lỗi. Tuy nhiên, với lỗi từ hợp lệ sai ngữ cảnh (real-word error) — ví dụ \"dành chiến thắng\" (đúng phải là \"giành\"), \"Tôi xem thử\" (ngữ cảnh email phải là \"thư\"), hay \"chính xát\"/\"sử lý\" — bản thân từ sai vẫn là một âm tiết tiếng Việt hợp lệ có tần suất cao. Nếu chỉ tính xác suất trên chính từ đó P(w_i), bộ phát hiện sẽ cho xác suất lỗi gần 0. Do đó, mô hình bắt buộc phải tính log-xác suất hai phía dựa trên các từ xung quanh P(w_i | w_{i-1}) · P(w_{i+1} | w_i) (trong Bigram LM) hoặc điểm tương thích P(w_i | w_{i-2}, w_{i-1}, w_{i+1}, w_{i+2}) (trong CBOW), và so sánh mức tăng Δ_context khi thay bằng ứng viên.")
    add_h2(doc, "3.2. Tại sao dùng TF-IDF thay vì (hoặc kết hợp với) Word2Vec CBOW?")
    add_p(doc, "TF-IDF và Word2Vec CBOW giải quyết hai lớp tín hiệu khác nhau trong bài toán sửa lỗi:")
    add_p(doc, "• Ở bộ phát hiện lỗi (Token Detector): Từ bị gõ sai chính tả thường là từ ngoài từ điển (OOV). CBOW cấp từ ánh xạ mọi từ OOV về cùng một trạng thái \"không có trong từ điển\", nên không phân biệt được \"hco\" (lỗi gõ từ \"học\") với một tên riêng hay từ hợp lệ hiếm. Ngược lại, TF-IDF trên n-gram ký tự (1–3 ký tự) nhìn thấy trực tiếp cấu trúc vần/ký tự bất thường bên trong token. Do đó, TF-IDF là thành phần nền tảng không thể thiếu, còn CBOW đóng vai trò bổ trợ ngữ cảnh xung quanh.")
    add_p(doc, "• Ở truy hồi ngữ cảnh câu lân cận (Phase 2): TF-IDF unigram+bigram khớp chính xác từ khoá miền hẹp (ví dụ \"email\", \"phong bì\" → \"thư\"), trong khi CBOW nắm quan hệ đồng nghĩa/liên tưởng khi câu lân cận dùng từ khác mặt chữ. Chương 5 trình bày thực nghiệm đối chứng trực tiếp cả 4 chế độ ở Detector lẫn 3 biến thể ở Phase 2.")

    # ---------------- 4. ĐỀ XUẤT GIẢI PHÁP (PHÂN RÕ PHƯƠNG PHÁP) ----------------
    add_h1(doc, "4. Đề xuất giải pháp (Phân rõ phương pháp)")
    add_h2(doc, "4.1. Phân định rõ các thành phần phương pháp")
    add_table(doc, ["Nhóm phương pháp", "Thành phần / Mô hình", "Vai trò & Nguồn gốc"], [
        ["Phương pháp đề xuất\n(Nhóm tự thiết kế & huấn luyện)", "1. Bộ sửa ML (TF-IDF ký tự + Bigram LM + Beam + Bảo vệ thực thể + 6 nhóm luật ngữ pháp)\n2. Lớp bảo toàn văn phong (căn chỉnh & xét duyệt từng phép sửa)\n3. Mô hình CBOW train-only trên corpus sạch\n4. Cấu hình kết hợp Hybrid (ViT5 + Bảo vệ thực thể + 6 luật ML + Bảo toàn)", "Pipeline lõi mặc định của sản phẩm; xử lý lỗi chính tả, ngữ pháp, viết hoa, dấu câu và chống sửa thừa trên CPU hoặc GPU."],
        ["Đối chứng tự huấn luyện\n(Nhóm tự cài đặt & train)", "BiLSTM + Attention cấp ký tự (PyTorch, 5,91M tham số)", "Đánh giá năng lực học trực tiếp quy luật chuỗi ký tự từ dữ liệu giả lập."],
        ["Đối chứng tiền huấn luyện ngoài\n(Chỉ suy luận)", "ViT5-base (nrl-ai/vn-spell-correction-base, 225,95M tham số) [24]", "Mốc mạnh bên ngoài cho lỗi chính tả tự nhiên; không huấn luyện lại."],
        ["Mở rộng thử nghiệm\n(Phase 1 & Phase 2)", "Đợt 1: Mở rộng ứng viên cụm từ Viet74K [22]\nĐợt 2: Xếp hạng lại theo câu lân cận (TF-IDF vs CBOW)", "Kiểm chứng CH3 về độ bao phủ từ điển và khử nhập nhằng theo ngữ cảnh."],
    ], caption="Bảng 1. Phân định rạch ròi phương pháp đề xuất của nhóm và các mô hình đối chứng.")

    add_h2(doc, "4.2. Khắc phục lỗi 'VNU' → 'NỮ' (Bảo vệ viết tắt in hoa, mã số và CamelCase)")
    add_p(doc, "Trong phiên bản trước, các từ viết tắt in hoa như VNU, TBA, NLP bị bộ phát hiện coi là token ngoài từ điển và sửa nhầm thành từ tiếng Việt gần âm (\"VNU\" → \"NỮ\", \"TBA\" → \"BÀ\", \"NLP\" → \"NẠP\", \"REST\" → \"WEST\", \"JSON\" → \"SƠN\"). Nhóm bổ sung cơ chế is_all_caps_sentence() và is_protected_entity() trong src/vn_text.py, đồng bộ vào cả ML Detector/Beam Search (src/baseline_ml.py), HybridCorrector (src/hybrid_model.py) và Lớp bảo toàn (src/preservation.py):")
    add_p(doc, "• Khoá mọi token có chứa chữ số (COVID-19, F0, 5G, K63, N05, ISO-9001, 2026); token viết hoa pha trộn CamelCase (FastAPI, PyTorch, HuggingFace, Viet74K); và token viết hoa toàn bộ độ dài ≥ 2 (VNU, TBA, ĐHQGHN, UTC, NLP, API) khi câu không phải câu hét viết hoa toàn bộ (tỷ lệ từ viết hoa ≤ 70% hoặc < 3 từ).")

    add_h2(doc, "4.3. Mở rộng phần ngữ pháp lên 6 nhóm quy tắc rõ ràng")
    add_table(doc, ["STT", "Nhóm lỗi ngữ pháp", "Quy tắc xử lý cụ thể", "Ví dụ"], [
        ["1", "Lặp hư từ (dup_function_word)", "Xoá hư từ lặp liền kề; bảo toàn từ láy hợp lệ (từ từ, ngày ngày, đời đời, người người, nhà nhà).", "\"đã đã hoàn thành\" → \"đã hoàn thành\""],
        ["2", "Quan hệ từ thừa liền kề (redundant_conjunction)", "Xoá quan hệ từ dư đứng ngay sau quan hệ từ tương ứng (nhưng nên, nên nhưng, vì do, do vì, tuy dù, dù tuy, bởi do, mặc dù tuy).", "\"Tuy xa nhưng nên vẫn đến\" → \"Tuy xa nhưng vẫn đến\""],
        ["3", "Cặp quan hệ từ lệch (wrong_conj_pair)", "Sửa cặp hô ứng: Vì/Do...nhưng → nên; Tuy/Mặc dù/Dù...nên → nhưng (tránh \"dù sao\"); Nếu...nhưng → thì; Không những/chỉ...nhưng...còn → mà.", "\"Vì mưa nhưng đường trơn\" → \"Vì mưa nên đường trơn\""],
        ["4", "Số nhiều & bị động kép (redundant_plural_passive)", "Loại bỏ trùng lặp chỉ tố số nhiều (các những → các, những các → những) và bị động kép (được bị → bị, bị được → được).", "\"Các những sinh viên\" → \"Các sinh viên\"; \"được bị hỏng\" → \"bị hỏng\""],
        ["5", "Khoảng trắng & dấu câu lặp (punct_spacing)", "Xoá khoảng trắng thừa trước [, . ; : ! ?], gộp dấu lặp (,, → ,; .. → . giữ ...), thêm khoảng trắng sau [, ; :] trước chữ cái; khoá URL/email/emoticon.", "\"Chiều nay , họp nhé .\" → \"Chiều nay, họp nhé.\""],
        ["6", "Viết hoa & dấu kết câu (casing_sentence_punct)", "Viết hoa chữ đầu câu, truecasing tên riêng phổ biến theo corpus (Việt Nam, Hà Nội...), bổ sung dấu . hoặc ? cuối câu trang trọng.", "\"sáng mai lớp kiểm tra\" → \"Sáng mai lớp kiểm tra.\""],
    ], caption="Bảng 2. Phạm vi 6 nhóm quy tắc ngữ pháp trong bản cập nhật.")

    add_h2(doc, "4.4. Cấu hình kết hợp Hybrid (ViT5 + Luật ML + Bảo toàn)")
    add_p(doc, "Thực nghiệm bản trước cho thấy ViT5 mạnh nhất về lỗi chính tả thật trên VSEC nhưng gần như bỏ qua lỗi viết hoa đầu câu, dấu kết câu và lỗi ngữ pháp (như giữ nguyên \"nhưng nên\" hoặc \"vì ... nhưng\"), đồng thời hay đoán sai trên từ viết tắt đời thường (như mn → mẹ/nên). Ngược lại, bộ luật ML xử lý tốt ngữ pháp, viết hoa, dấu câu nhưng kém ViT5 ở chính tả ngữ cảnh sâu. Do đó, HybridCorrector (src/hybrid_model.py) kết hợp: (1) ViT5 sửa chính tả/dấu; (2) căn chỉnh với câu gốc để khôi phục thực thể khoá (VNU, mã số, biểu cảm) và khử nhập nhằng viết tắt theo ngữ cảnh hai chiều bằng BigramLM (cho các nghĩa viết tắt như nc → nước / nói chuyện, mn → mọi người đấu điểm trực tiếp với ứng viên ViT5 dựa trên từ đứng trước và đứng sau); (3) Phrase Truecasing 2–4 âm tiết học thống kê từ corpus (Hồ Chí Minh, Hà Nội, Việt Nam, Đà Nẵng…) + 6 nhóm quy tắc ngữ pháp & dấu câu ML; (4) đi qua cùng lớp bảo toàn văn phong.")

    add_h2(doc, "4.5. Nâng cấp giao diện sản phẩm (Web Studio, Extension & Gradio)")
    add_p(doc, "Khắc phục nhược điểm giao diện cũ còn thô sơ ('UI lỏ'), hệ thống được nâng cấp đồng bộ ở 3 điểm tiếp xúc: (i) Studio Web tích hợp ngay trong FastAPI (GET /, backend/static/) với bố cục 2 cột soạn thảo & duyệt sửa trực quan, tô màu diff trực tiếp theo từng loại lỗi, chip mẫu thử nhanh, bộ lọc Đã sửa / Chỉ gợi ý, nút nhận/hoàn tác toàn bộ, và tab So sánh 4 mô hình song song qua endpoint mới POST /v1/compare; (ii) Tiện ích Chrome/Edge Manifest V3 cập nhật bảng màu đồng nhất và bổ sung mô hình Hybrid; (iii) Gradio app.py đặt Hybrid làm mặc định với giao diện hiện đại hơn.")

    # ---------------- 5. THỰC NGHIỆM VÀ KẾT QUẢ ----------------
    add_h1(doc, "5. Thực nghiệm và kết quả")
    add_h2(doc, "5.1. Dữ liệu (Phân tầng tách biệt & Kiểm chứng 0-rò-rỉ)")
    ind = data["audit"]["test_independent_real"]
    hc = data["audit"]["test_hard_clean"]
    p2c = data["audit"]["phase2_context"]
    add_table(doc, ["Tầng dữ liệu", "Tên tập", "Số mẫu", "Câu đúng", "Mục đích & Kiểm chứng tách biệt"], [
        ["Tầng 1:\nHuấn luyện & Từ điển", "Train (giả lập)\nCorpus LM & CBOW", "152.400\n211.396", "30.573\n—", "Trích từ split train của nrl-ai [23] + câu hội thoại mẫu. Dùng để train ML Detector, Bigram LM, CBOW và BiLSTM."],
        ["Tầng 2:\nTinh chỉnh (Dev)", "Validation\nContext Dev (Phase 2)", "800\n30 (15 cặp)", "160\n—", "Chọn (τ, κ), margin bảo toàn và trọng số ω. Hoàn toàn tách biệt với test."],
        ["Tầng 3:\nKiểm thử hồi quy\n(đã xem khi phát triển)", "Test giả lập\nTest VSEC [3]\nBộ thủ công cũ", "1.653\n1.000\n95", "289\n200\n40", "Đo phân phối tổng hợp, lỗi gõ thật VSEC và kiểm thử hồi quy các luật đã biết."],
        ["Tầng 4:\nKiểm thử độc lập mới\n(chưa dùng khi phát triển)", "Lỗi thật độc lập\nCâu đúng khó\nContext Test (Phase 2)", f"{ind['n']}\n{hc['n']}\n{p2c['test_sentences']} ({p2c['test_pairs']} cặp)", f"{ind['by_error_type']['none']}\n{hc['n']}\n—", f"Tự biên soạn mới hoàn toàn: 0 trùng norm_key với Train/Val/Test/VSEC/LM; trùng 5-gram tối đa {ind['max_5gram_overlap']:.2f} (độc lập) và {hc['max_5gram_overlap']:.2f} (đúng khó)."],
    ], caption="Bảng 3. Phân tầng dữ liệu huấn luyện, phát triển, hồi quy và kiểm thử độc lập mới.")

    add_h2(doc, "5.2. Môi trường chạy & Một checkpoint ML thống nhất")
    env = data["env"]
    ck = env["checkpoints"]
    add_p(doc, f"Toàn bộ các bảng thực nghiệm từ KB1 đến KB8 đều được chạy lại trên CÙNG MỘT MÔI TRƯỜNG: {env['os']}, Python {env['python']}, PyTorch {env['torch']} (CUDA {env['cuda_version']}), GPU {env['gpu_name']}, Transformers {env['transformers']}, scikit-learn {env['sklearn']}; sử dụng CÙNG MỘT CHECKPOINT ML duy nhất ml_baseline.pkl (SHA-256: {ck['ml_baseline_sha256'][:12]}…) và CBOW cbow_lm.pt (SHA-256: {ck['cbow_lm_sha256'][:12]}…), BiLSTM ({ck['bilstm_attention_sha256'][:12]}…), ViT5 (commit {ck['vit5_commit_hash'][:12]}…).")

    # KB1
    add_h2(doc, "5.3. Kết quả KB1: So sánh 4 mô hình sau lớp bảo toàn trên cả 5 tập")
    kb1_rows = []
    set_labels = [
        ("test", "Giả lập (1.653)"),
        ("test_vsec", "VSEC (1.000)"),
        ("test_real", "Thủ công (95)"),
        ("test_independent_real", "Độc lập lỗi thật (200)"),
        ("test_hard_clean", "Câu đúng khó (100)"),
    ]
    m_labels = [("ml", "ML (đề xuất)"), ("bilstm", "BiLSTM"), ("transformer", "ViT5"), ("hybrid", "Hybrid (ViT5+ML)")]
    for skey, sname in set_labels:
        raw0 = data["all"][skey]["ml"]["raw"]
        kb1_rows.append([sname, "Không sửa", pct(raw0["cer_before"]), pct(raw0["wer_before"]),
                         pct(raw0["exact_match_input"]), "—", "100,00%"])
        for mk, mname in m_labels:
            pm = data["all"][skey][mk]["preserve"]
            kb1_rows.append([sname, mname, pct(pm["cer_after"]), pct(pm["wer_after"]),
                             pct(pm["exact_match"]), pct(pm["edit_f05"]), pct(pm["clean_kept_rate"])])
    add_table(doc, ["Tập dữ liệu", "Mô hình", "CER ↓", "WER ↓", "Khớp câu ↑", "F0,5 ↑", "Giữ câu đúng ↑"], kb1_rows,
              caption="Bảng 4 (KB1). Kết quả tổng hợp 4 mô hình sau lớp bảo toàn trên cùng môi trường và checkpoint thống nhất.")
    add_figure(doc, FIG / "fig1_wer_comparison.png", "Hình 1. Tỷ lệ lỗi từ (WER %) đầu ra thô và sau lớp bảo toàn trên 5 tập dữ liệu.")
    add_figure(doc, FIG / "fig2_error_type_em.png", "Hình 2. Exact Match theo từng loại lỗi trên tập giả lập và tập lỗi thật độc lập.")

    # KB2 Bootstrap
    add_h2(doc, "5.4. Kết quả KB2: Bootstrap ghép cặp trên cả 5 tập (bao gồm VSEC)")
    boot_rows = []
    pair_names = [
        ("bilstm - ml", "BiLSTM − ML"),
        ("transformer - ml", "ViT5 − ML"),
        ("hybrid - ml", "Hybrid − ML"),
        ("hybrid - transformer", "Hybrid − ViT5"),
        ("hybrid - bilstm", "Hybrid − BiLSTM"),
    ]
    for skey, sname in set_labels:
        for pkey, pname in pair_names:
            b = data["boot"]["sets"][skey][pkey]
            boot_rows.append([
                sname, pname,
                ci_str(b["delta_em"]), ci_str(b["delta_wer"]), ci_str(b["delta_f05"]),
                f"{b['only_A_correct']} / {b['only_B_correct']}"
            ])
    add_table(doc, ["Tập", "A − B", "Δ Khớp câu (pp)", "Δ WER (pp)", "Δ F0,5 (pp)", "Chỉ A / Chỉ B đúng"], boot_rows,
              caption="Bảng 5 (KB2). Chênh lệch ghép cặp (điểm phần trăm) kèm khoảng tin cậy bootstrap 95% (5.000 lượt, seed=2026) — đã bao gồm VSEC.")

    # KB3 Preservation ablation
    add_h2(doc, "5.5. Kết quả KB3: Bóc tách lớp bảo toàn (Đầu ra thô → Sau bảo toàn)")
    kb3_rows = []
    for skey, sname in [("test", "Giả lập"), ("test_vsec", "VSEC"), ("test_independent_real", "Độc lập"), ("test_hard_clean", "Đúng khó")]:
        for mk, mname in m_labels:
            r_m = data["all"][skey][mk]["raw"]
            p_m = data["all"][skey][mk]["preserve"]
            kb3_rows.append([
                sname, mname,
                f"{pct(r_m['wer_after'])} → {pct(p_m['wer_after'])}",
                f"{pct(r_m['exact_match'])} → {pct(p_m['exact_match'])}",
                f"{pct(r_m['clean_kept_rate'])} → {pct(p_m['clean_kept_rate'])}",
                f"{r_m['expressive_tokens_lost']} → {p_m['expressive_tokens_lost']}",
            ])
    add_table(doc, ["Tập", "Mô hình", "WER ↓", "Khớp câu ↑", "Giữ câu đúng ↑", "Biểu cảm mất ↓"], kb3_rows,
              caption="Bảng 6 (KB3). Tác động của lớp bảo toàn từ đầu ra thô sang sau bảo toàn.")

    # KB4 Latency & Size
    add_h2(doc, "5.6. Kết quả KB4: Dung lượng và độ trễ trên cùng máy Windows 11 + RTX 4050")
    kb4_rows = []
    for mk, mname in m_labels:
        sz = data["size"][mk]
        lt = data["lat"][mk]
        params = f"{sz['params']:,}".replace(",", ".") if sz.get("params") else "—"
        cpu_s = f"{lt['cpu_ms']:.2f} ± {lt.get('cpu_ms_std', 0):.2f}"
        gpu_s = f"{lt['gpu_ms']:.2f} ± {lt.get('gpu_ms_std', 0):.2f}" if "gpu_ms" in lt else "—"
        kb4_rows.append([mname, f"{sz['file_mb']:.2f}", params, cpu_s, gpu_s])
    add_table(doc, ["Mô hình", "Dung lượng (MB)", "Số tham số", "CPU (ms/câu)", "GPU (ms/câu)"], kb4_rows,
              caption="Bảng 7 (KB4). Dung lượng mô hình và độ trễ trung bình ± độ lệch chuẩn qua 3 lượt đo (batch=1, gồm bảo toàn).")
    add_figure(doc, FIG / "latency.png", "Hình 3. Thời gian suy luận trung bình mỗi câu (trục log) của 4 mô hình trên cùng môi trường.")

    # KB5 VNU Before/After
    add_h2(doc, "5.7. Kết quả KB5: Trước và Sau khi sửa lỗi 'VNU' → 'NỮ'")
    vnu = data["vnu"]
    vnu_rows = []
    for skey, sname in set_labels:
        b = vnu["sets"][skey]["ml_before"]
        a = vnu["sets"][skey]["ml_after"]
        h = vnu["sets"][skey]["hybrid_after"]
        vnu_rows.append([
            sname,
            f"WER {pct(b['wer_after'])} · EM {pct(b['exact_match'])} · Giữ {pct(b['clean_kept_rate'])}",
            f"WER {pct(a['wer_after'])} · EM {pct(a['exact_match'])} · Giữ {pct(a['clean_kept_rate'])}",
            f"WER {pct(h['wer_after'])} · EM {pct(h['exact_match'])} · Giữ {pct(h['clean_kept_rate'])}",
        ])
    add_table(doc, ["Tập dữ liệu", "ML trước sửa VNU", "ML sau sửa VNU", "Hybrid sau sửa VNU"], vnu_rows,
              caption="Bảng 8 (KB5a). So sánh chỉ số Trước và Sau khi bổ sung bảo vệ viết tắt in hoa, mã số và CamelCase.")

    hc_cat_names = [
        ("acronyms_codes", "Viết tắt & mã số (VNU, TBA, API, F0, ISO-9001)"),
        ("proper_nouns", "Tên riêng (Nguyễn Quang Trung, Buôn Ma Thuột...)"),
        ("technical_terms", "Thuật ngữ CS/NLP (tokenizer, embedding, CBOW...)"),
        ("rare_words_reduplications", "Từ hiếm & từ láy (cáu bẳn, khấp khểnh, từ từ...)"),
        ("expressive_informal", "Biểu cảm, URL, email (hihi, :)), https://...)"),
    ]
    hc_rows = []
    for ck_, cname in hc_cat_names:
        mb = vnu["hard_clean_by_category"]["ml_before"][ck_]
        ma = vnu["hard_clean_by_category"]["ml_after"][ck_]
        ha = vnu["hard_clean_by_category"]["hybrid_after"][ck_]
        hc_rows.append([cname, f"{mb['kept']}/{mb['total']} ({pct(mb['rate'], 0)})",
                        f"{ma['kept']}/{ma['total']} ({pct(ma['rate'], 0)})",
                        f"{ha['kept']}/{ha['total']} ({pct(ha['rate'], 0)})"])
    add_table(doc, ["Nhóm câu đúng khó (20 câu/nhóm)", "ML trước sửa", "ML sau sửa", "Hybrid sau sửa"], hc_rows,
              caption="Bảng 9 (KB5b). Tỷ lệ giữ nguyên câu đúng theo 5 nhóm trên tập 100 câu đúng khó.")

    probe_rows = [[p["input"], p["ml_before"], p["ml_after"], p["hybrid_after"]] for p in vnu["probes"]]
    add_table(doc, ["Đầu vào mẫu", "ML trước sửa", "ML sau sửa", "Hybrid sau sửa"], probe_rows,
              caption="Bảng 10 (KB5c). Đối chiếu trực tiếp trên các câu chứa VNU, TBA, NLP, REST, JSON, ISO-9001.")
    add_figure(doc, FIG / "fig3_hard_clean_vnu.png", "Hình 4. Tỷ lệ giữ nguyên trên 5 nhóm câu đúng khó và cải thiện trước/sau sửa lỗi VNU.")

    # KB6 Grammar Breakdown
    add_h2(doc, "5.8. Kết quả KB6: Phân tích chi tiết 6 nhóm lỗi ngữ pháp")
    g_names = [
        ("dup_function_word", "1. Lặp hư từ (đã đã, của của)"),
        ("redundant_conjunction", "2. Quan hệ từ thừa liền kề (nhưng nên, vì do)"),
        ("wrong_conj_pair", "3. Cặp quan hệ từ lệch (vì..nhưng, tuy..nên, nếu..nhưng)"),
        ("redundant_plural_passive", "4. Số nhiều / bị động kép thừa (các những, được bị)"),
        ("punct_spacing", "5. Khoảng trắng quanh dấu câu & dấu lặp"),
        ("casing_sentence_punct", "6. Viết hoa đầu câu & dấu kết câu"),
    ]
    g_rows = []
    for gk, gname in g_names:
        g_rows.append([
            gname,
            pct(data["gram"]["models"]["ml"][gk]["exact_match"], 0),
            pct(data["gram"]["models"]["bilstm"][gk]["exact_match"], 0),
            pct(data["gram"]["models"]["transformer"][gk]["exact_match"], 0),
            pct(data["gram"]["models"]["hybrid"][gk]["exact_match"], 0),
        ])
    add_table(doc, ["Loại lỗi ngữ pháp (n=10/nhóm)", "ML", "BiLSTM", "ViT5", "Hybrid"], g_rows,
              caption="Bảng 11 (KB6). Tỷ lệ sửa đúng hoàn toàn (%) theo từng nhóm lỗi ngữ pháp trên tập lỗi thật độc lập.")
    add_figure(doc, FIG / "fig4_grammar_breakdown.png", "Hình 5. So sánh độ chính xác theo 6 nhóm lỗi ngữ pháp.")

    # KB7 Surrounding Context & TF-IDF vs CBOW
    add_h2(doc, "5.9. Kết quả KB7: Thực nghiệm giải đáp xác suất từ xung quanh và TF-IDF vs CBOW")
    det = data["det"]["modes"]
    det_rows = []
    det_labels = [
        ("tfidf_only", "1. TF-IDF chỉ trên từ đó (không ngữ cảnh)"),
        ("cbow_only", "2. CBOW chỉ từ các từ xung quanh (không TF-IDF)"),
        ("tfidf_bigram", "3. TF-IDF + Bigram ngữ cảnh (ML mặc định)"),
        ("tfidf_bigram_cbow", "4. TF-IDF + Bigram + CBOW xung quanh"),
    ]
    for mk, mname in det_labels:
        vsec_d = det[mk]["sets"]["test_vsec"]["detector"]
        vsec_e = det[mk]["sets"]["test_vsec"]["e2e_preserve"]
        ind_d = det[mk]["sets"]["test_independent_real"]["detector"]
        ind_e = det[mk]["sets"]["test_independent_real"]["e2e_preserve"]
        det_rows.append([
            mname,
            pct(vsec_d["tok_f1"]), pct(vsec_d["realword_error_recall"]), pct(vsec_d["oov_error_recall"]),
            pct(vsec_e["wer_after"]), pct(ind_d["tok_f1"]), pct(ind_e["exact_match"]),
        ])
    add_table(doc, ["Chế độ đặc trưng Detector", "VSEC Tok F1", "VSEC Real-word Rec", "VSEC OOV Rec", "VSEC WER", "Độc lập Tok F1", "Độc lập EM"], det_rows,
              caption="Bảng 12 (KB7a). Đối chứng Detector: chỉ xét từ đơn lẻ vs xét từ xung quanh, và TF-IDF vs CBOW.")

    p2c_res = data["p2cmp"]
    p2_rows = [
        ["Không ngữ cảnh (ω = 0)", "0", pct(p2c_res["no_context"]["ranking_accuracy"]),
         f"{p2c_res['no_context']['contrast_pairs_both_correct']}/50", pct(p2c_res["no_context"]["end_to_end_accuracy"])],
        ["TF-IDF câu lân cận", str(int(p2c_res["tfidf"]["frozen_weight"])),
         pct(p2c_res["tfidf"]["frozen_test_ranking"]["accuracy"]),
         f"{p2c_res['tfidf']['frozen_test_ranking']['contrast_pairs_both_correct']}/50",
         pct(p2c_res["tfidf"]["end_to_end_accuracy"])],
        ["CBOW ngữ nghĩa (train-only)", str(int(p2c_res["cbow"]["frozen_weight"])),
         pct(p2c_res["cbow"]["frozen_test_ranking"]["accuracy"]),
         f"{p2c_res['cbow']['frozen_test_ranking']['contrast_pairs_both_correct']}/50",
         pct(p2c_res["cbow"]["end_to_end_accuracy"])],
        ["Kết hợp TF-IDF + CBOW", str(int(p2c_res["tfidf_cbow"]["frozen_weight"])),
         pct(p2c_res["tfidf_cbow"]["frozen_test_ranking"]["accuracy"]),
         f"{p2c_res['tfidf_cbow']['frozen_test_ranking']['contrast_pairs_both_correct']}/50",
         pct(p2c_res["tfidf_cbow"]["end_to_end_accuracy"])],
    ]
    add_table(doc, ["Phương pháp ngữ cảnh (50 cặp = 100 câu)", "ω đóng băng trên dev", "Xếp hạng đúng ↑", "Cặp đúng cả 2 phía ↑", "Sửa đầu cuối đúng ↑"], p2_rows,
              caption="Bảng 13 (KB7b). Thử nghiệm ngữ cảnh Phase 2 mở rộng (15 cặp dev, 50 cặp test, lưới ω ∈ [0..512]).")
    add_figure(doc, FIG / "fig5_cbow_vs_tfidf.png", "Hình 6. (a) So sánh Detector TF-IDF vs CBOW và vai trò ngữ cảnh xung quanh; (b) Độ chính xác Phase 2 theo lưới ω mở rộng.")

    # KB8 Product & Phase 1 regression
    add_h2(doc, "5.10. Kết quả KB8: Kiểm thử API tài liệu & Phase 1 trên cùng checkpoint thống nhất")
    kb8_rows = []
    for skey, sname in set_labels:
        lp = data["prod"]["sets"][skey]["legacy_pipeline"]
        pp_ = data["prod"]["sets"][skey]["product_document_pipeline"]
        kb8_rows.append([sname, "Pipeline câu (ML)", pct(lp["wer_after"]), pct(lp["exact_match"]), pct(lp["edit_f05"]), pct(lp["clean_kept_rate"])])
        kb8_rows.append([sname, "API tài liệu (/v1/check)", pct(pp_["wer_after"]), pct(pp_["exact_match"]), pct(pp_["edit_f05"]), pct(pp_["clean_kept_rate"])])
    add_table(doc, ["Tập dữ liệu", f"Pipeline (cùng SHA-256 {ck['ml_baseline_sha256'][:8]}…)", "WER ↓", "Khớp câu ↑", "F0,5 ↑", "Giữ câu đúng ↑"], kb8_rows,
              caption="Bảng 14 (KB8). Đối chứng API tài liệu và pipeline câu trên cùng checkpoint ML thống nhất.")

    # ---------------- 5.11 ĐÁNH GIÁ & TỔNG KẾT ----------------
    add_h2(doc, "5.11. Tổng hợp trả lời các câu hỏi nghiên cứu và hạn chế")
    ml_mb_str = f"{data['size']['ml']['file_mb']:.2f}".replace(".", ",")
    add_p(doc, f"CH1 & Cấu hình Hybrid: Trên cùng checkpoint và môi trường thống nhất, cấu hình kết hợp Hybrid (ViT5 + Bảo vệ thực thể + Khử nhập nhằng viết tắt hai chiều + Phrase Truecasing + 6 luật ML + Bảo toàn) đạt kết quả vượt trội trên các tập lỗi thực tế nhờ kết hợp độ chính xác chính tả của ViT5 với quy tắc ngữ pháp/viết hoa/dấu câu và lớp chọn lọc ngữ cảnh của ML. Trong khi đó, ML Baseline ({ml_mb_str} MB, chạy CPU nhanh hơn ~100 lần) vẫn là lựa chọn tối ưu khi triển khai tài nguyên hạn chế.", bold_prefix="")
    add_p(doc, "CH2 & Bảo vệ VNU: Việc bổ sung cơ chế bảo vệ token viết hoa toàn bộ, token chứa chữ số và CamelCase đã sửa triệt để các lỗi như VNU → NỮ, TBA → BÀ, NLP → NẠP, nâng tỷ lệ giữ nguyên trên nhóm Viết tắt & Mã số của tập 100 câu đúng khó lên rõ rệt (Bảng 9).", bold_prefix="")
    tf_rk = pct(p2c_res["tfidf"]["frozen_test_ranking"]["accuracy"])
    cb_rk = pct(p2c_res["cbow"]["frozen_test_ranking"]["accuracy"])
    hy_rk = pct(p2c_res["tfidf_cbow"]["frozen_test_ranking"]["accuracy"])
    hy_w = int(p2c_res["tfidf_cbow"]["frozen_weight"])
    tf_e2e = pct(p2c_res["tfidf"]["end_to_end_accuracy"])
    cb_e2e = pct(p2c_res["cbow"]["end_to_end_accuracy"])
    add_p(doc, f"CH3 & Câu hỏi trên lớp: Thử nghiệm Detector chứng minh việc xét xác suất theo từ xung quanh (Bigram/CBOW) làm tăng mạnh recall đối với lỗi từ hợp lệ (real-word), trong khi TF-IDF ký tự giữ vai trò quyết định để bắt lỗi OOV; kết hợp cả TF-IDF, Bigram và CBOW cho hiệu quả tốt nhất. Ở Phase 2 trên 50 cặp tương phản (100 câu) với lưới ω ∈ [0..512], CBOW tăng độ chính xác xếp hạng ứng viên từ {tf_rk} (TF-IDF) lên {cb_rk} (CBOW) và {hy_rk} (TF-IDF+CBOW tại ω={hy_w}). Ngược lại, ở bước sửa đầu cuối (end-to-end), TF-IDF thưa đạt {tf_e2e} so với {cb_e2e} khi dùng CBOW dày trong ContextLM, do CBOW gán điểm tương đồng khác 0 lên cả các từ chức năng/không phải mục tiêu khi giải mã beam search; vì vậy TF-IDF phù hợp cho giai đoạn tìm kiếm câu, còn kết hợp TF-IDF + CBOW mạnh nhất cho xếp hạng lại ứng viên.", bold_prefix="")
    add_p(doc, "Giới hạn phạm vi & Hướng phát triển: Phrase Truecasing 2–4 âm tiết học từ corpus đã xử lý tốt các địa danh và tên riêng phổ biến (Hồ Chí Minh, Hà Nội, Việt Nam, Đà Nẵng…), tuy nhiên các tên người hoàn toàn mới chưa từng xuất hiện trong corpus (cần mô-đun NER tiếng Việt chuyên biệt) và bài toán khôi phục dấu cho toàn câu không dấu (Vietnamese Diacritic Restoration) nằm ngoài phân bố lỗi của VSEC và được định hướng cho giai đoạn phát triển tiếp theo.", bold_prefix="")

    # ---------------- 6. KẾT LUẬN ----------------
    add_h1(doc, "6. Kết luận")
    add_p(doc, "Đề tài đã hoàn thiện hệ thống GrammarCheck gồm: bộ sửa ML nhẹ chạy CPU, bộ sửa Hybrid (ViT5 + Luật ML + Bảo toàn), lớp bảo toàn văn phong từng phép sửa, mô-đun CBOW train-only, API FastAPI tích hợp Studio Web trực quan, tiện ích Chrome/Edge và ứng dụng Flutter. Tất cả các phản hồi của giảng viên hướng dẫn đã được giải quyết bằng mã nguồn chạy thực tế và bộ thực nghiệm chuẩn hoá trên một môi trường, một checkpoint duy nhất kèm 2 tập dữ liệu độc lập 0-rò-rỉ và bootstrap trên cả VSEC.")

    # ---------------- TÀI LIỆU THAM KHẢO ----------------
    add_h1(doc, "Tài liệu tham khảo")
    refs = [
        "[1] Pham TH, Pham XK, Le-Hong P. On the Use of Machine Translation-Based Approaches for Vietnamese Diacritic Restoration. arXiv preprint arXiv:1709.07104. 2017.",
        "[2] Náplava J, Straka M, Straňák P, Hajič J. Diacritics Restoration Using Neural Networks. Proceedings of LREC. 2018.",
        "[3] Do DT, Nguyen HT, Bui TN, Vo HD. VSEC: Transformer-based Model for Vietnamese Spelling Correction. arXiv preprint arXiv:2111.00640. 2021.",
        "[4] Ngo Trung H, Tran Ham D, Huynh T, Hoang K. A Combination of BERT and Transformer for Vietnamese Spelling Correction. arXiv preprint arXiv:2405.02573. 2024.",
        "[5] Huynh HTN, Nguyen LST, Nguyen NH, Nguyen HM, Quan TT. A Two-Stage Vietnamese Spelling Correction Pipeline Combining Underthesea and BARTpho. VNU Journal of Science: Computer Science and Communication Engineering. 2026;42(3):87–99.",
        "[6] Nguyen TN, Le TP, Nguyen KV. ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text. Proceedings of EACL. 2024:1421–1437.",
        "[7] Wu H, Wang W, Wan Y, Jiao W, Lyu MR. ChatGPT or Grammarly? Evaluating ChatGPT on Grammatical Error Correction Benchmark. arXiv preprint arXiv:2303.13648. 2023.",
        "[8] Fang T, Yang S, Lan K, Wong DF, Hu J, Chao LS, Zhang Y. Is ChatGPT a Highly Fluent Grammatical Error Correction System? arXiv preprint arXiv:2304.01746. 2023.",
        "[9] Qu F, Tang C, Wu Y. Evaluating the Capability of Large-scale Language Models on Chinese Grammatical Error Correction Task. arXiv preprint arXiv:2307.03972. 2023.",
        "[10] Chollampatt S, Ng HT. Neural Quality Estimation of Grammatical Error Correction. Proceedings of EMNLP. 2018.",
        "[11] Liu Z, Yi X, Sun M, Yang L, Chua TS. Neural Quality Estimation with Multiple Hypotheses for Grammatical Error Correction. Proceedings of NAACL. 2021.",
        "[12] Levenshtein VI. Binary Codes Capable of Correcting Deletions, Insertions, and Reversals. Soviet Physics Doklady. 1966;10(8):707–710.",
        "[13] Kernighan MD, Church KW, Gale WA. A Spelling Correction Program Based on a Noisy Channel Model. Proceedings of COLING. 1990.",
        "[14] Ney H, Essen U, Kneser R. On Structuring Probabilistic Dependences in Stochastic Language Modelling. Computer Speech & Language. 1994;8(1):1–38.",
        "[15] Hochreiter S, Schmidhuber J. Long Short-Term Memory. Neural Computation. 1997;9(8):1735–1780.",
        "[16] Luong MT, Pham H, Manning CD. Effective Approaches to Attention-based Neural Machine Translation. Proceedings of EMNLP. 2015:1412–1421.",
        "[17] Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. Advances in Neural Information Processing Systems. 2017;30.",
        "[18] Raffel C, Shazeer N, Roberts A, et al. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. JMLR. 2020;21(140):1–67.",
        "[19] Phan L, Tran H, Nguyen H, Trinh TH. ViT5: Pretrained Text-to-Text Transformer for Vietnamese Language Generation. NAACL SRW. 2022:136–142.",
        "[20] Bryant C, Felice M, Briscoe T. Automatic Annotation and Evaluation of Error Types for Grammatical Error Correction. Proceedings of ACL. 2017:793–805.",
        "[21] Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman & Hall/CRC. 1993.",
        f"[22] Duyet LV. Vietnamese Wordlist (Viet74K). Phiên bản: commit trên nhánh master (tệp Viet74K.txt, 74.000+ mục từ; giấy phép MIT). URL: https://github.com/duyet/vietnamese-wordlist (truy cập ngày 15/12/2026).",
        "[23] Neural Research Lab (nrl-ai). vn-spell-correction-train Dataset (Giấy phép CC-BY-SA-4.0; split train & validation). Phiên bản: Hugging Face Hub dataset repository `nrl-ai/vn-spell-correction-train`. URL: https://huggingface.co/datasets/nrl-ai/vn-spell-correction-train (truy cập ngày 15/12/2026).",
        f"[24] Neural Research Lab (nrl-ai). vn-spell-correction-base (ViT5-base fine-tuned for Vietnamese spelling correction; Giấy phép Apache-2.0). Phiên bản: Hugging Face commit `{ck['vit5_commit_hash']}`. URL: https://huggingface.co/nrl-ai/vn-spell-correction-base (truy cập ngày 15/12/2026).",
        "[25] Mikolov T, Chen K, Corrado G, Dean J. Efficient Estimation of Word Representations in Vector Space (CBOW & Skip-gram). arXiv preprint arXiv:1301.3781. 2013.",
    ]
    for r in refs:
        p = doc.add_paragraph(r)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        for run in p.runs:
            run.font.size = Pt(11)

    p_repo = doc.add_paragraph()
    p_repo.paragraph_format.space_before = Pt(8)
    rr = p_repo.add_run("Mã nguồn sản phẩm: https://github.com/maliahnart/GrammarCheck (nhánh Thuan)")
    rr.bold = True

    out_docs = ROOT / "docs/GrammarCheck_Nhom07_N05_updated.docx"
    out_docs.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_docs)
    dl_path = Path(r"C:\Users\LOQ\Downloads\GrammarCheck_Nhom07_N05_updated.docx")
    shutil.copy2(out_docs, dl_path)
    print(f"Saved DOCX: {out_docs} ({out_docs.stat().st_size / 1024:.1f} KB)")
    print(f"Copied DOCX: {dl_path}")


def build_report_md(data: dict):
    env = data["env"]
    ck = env["checkpoints"]
    lines = [
        "# Báo cáo kỹ thuật GrammarCheck (Cập nhật toàn diện)",
        "",
        f"- **Môi trường thống nhất:** `{env['os']}`, Python `{env['python']}`, PyTorch `{env['torch']}`, GPU `{env['gpu_name']}`, scikit-learn `{env['sklearn']}`, Transformers `{env['transformers']}`",
        f"- **Checkpoint ML thống nhất (SHA-256):** `{ck['ml_baseline_sha256']}`",
        f"- **CBOW train-only (SHA-256):** `{ck['cbow_lm_sha256']}`",
        f"- **ViT5 commit:** `{ck['vit5_commit_hash']}`",
        "",
        "## 1. Kết quả tổng hợp KB1 (4 mô hình sau lớp bảo toàn trên 5 tập)",
        "",
        "| Tập | Mô hình | CER ↓ | WER ↓ | Exact Match ↑ | F0.5 ↑ | Giữ câu đúng ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for skey, sname in [
        ("test", "Giả lập (1.653)"),
        ("test_vsec", "VSEC (1.000)"),
        ("test_real", "Thủ công (95)"),
        ("test_independent_real", "Độc lập lỗi thật (200)"),
        ("test_hard_clean", "Câu đúng khó (100)"),
    ]:
        r0 = data["all"][skey]["ml"]["raw"]
        lines.append(f"| {sname} | Không sửa | {pct(r0['cer_before'])} | {pct(r0['wer_before'])} | {pct(r0['exact_match_input'])} | — | 100,00% |")
        for mk, mname in [("ml", "ML (đề xuất)"), ("bilstm", "BiLSTM"), ("transformer", "ViT5"), ("hybrid", "Hybrid (ViT5+ML)")]:
            pm = data["all"][skey][mk]["preserve"]
            lines.append(f"| {sname} | {mname} | {pct(pm['cer_after'])} | {pct(pm['wer_after'])} | {pct(pm['exact_match'])} | {pct(pm['edit_f05'])} | {pct(pm['clean_kept_rate'])} |")

    lines.extend(["", "## 2. Bootstrap ghép cặp trên 5 tập (gồm VSEC)", "",
                  "| Tập | A − B | Δ EM (pp) [95% CI] | Δ WER (pp) [95% CI] | Chỉ A / Chỉ B |",
                  "|---|---|---:|---:|---:|"])
    for skey in ["test", "test_vsec", "test_real", "test_independent_real", "test_hard_clean"]:
        for pkey in ["bilstm - ml", "transformer - ml", "hybrid - ml", "hybrid - transformer", "hybrid - bilstm"]:
            b = data["boot"]["sets"][skey][pkey]
            lines.append(f"| {skey} | {pkey} | {ci_str(b['delta_em'])} | {ci_str(b['delta_wer'])} | {b['only_A_correct']}/{b['only_B_correct']} |")

    lines.extend(["", "## 3. Trước vs Sau sửa lỗi VNU", "",
                  "| Đầu vào | ML trước sửa | ML sau sửa | Hybrid sau sửa |",
                  "|---|---|---|---|"])
    for p in data["vnu"]["probes"]:
        lines.append(f"| {p['input']} | {p['ml_before']} | {p['ml_after']} | {p['hybrid_after']} |")

    lines.extend(["", "## 4. Độ chính xác theo 6 nhóm lỗi ngữ pháp (test_independent_real)", "",
                  "| Nhóm lỗi ngữ pháp | ML | BiLSTM | ViT5 | Hybrid |",
                  "|---|---:|---:|---:|---:|"])
    for gk, vals in data["gram"]["subtypes"].items():
        lines.append(f"| {gk} | {pct(vals['ml'], 0)} | {pct(vals['bilstm'], 0)} | {pct(vals['transformer'], 0)} | {pct(vals['hybrid'], 0)} |")

    lines.extend(["", "## 5. Đối chứng Detector: Từ đơn lẻ vs Ngữ cảnh xung quanh & TF-IDF vs CBOW", "",
                  "| Chế độ | VSEC Tok F1 | VSEC Real-word Rec | VSEC OOV Rec | VSEC WER | Độc lập EM |",
                  "|---|---:|---:|---:|---:|---:|"])
    for mk, mdata in data["det"]["modes"].items():
        vd = mdata["sets"]["test_vsec"]["detector"]
        ve = mdata["sets"]["test_vsec"]["e2e_preserve"]
        ie = mdata["sets"]["test_independent_real"]["e2e_preserve"]
        lines.append(f"| {mk} | {pct(vd['tok_f1'])} | {pct(vd['realword_error_recall'])} | {pct(vd['oov_error_recall'])} | {pct(ve['wer_after'])} | {pct(ie['exact_match'])} |")

    p2c = data["p2cmp"]
    lines.extend(["", "## 6. Phase 2 ngữ cảnh mở rộng (50 cặp tương phản = 100 câu, lưới ω ∈ [0..512])", "",
                  "| Phương pháp | ω đóng băng | Ranking Acc | Cặp đúng cả 2 | E2E Acc |",
                  "|---|---:|---:|---:|---:|",
                  f"| Không ngữ cảnh | 0 | {pct(p2c['no_context']['ranking_accuracy'])} | {p2c['no_context']['contrast_pairs_both_correct']}/50 | {pct(p2c['no_context']['end_to_end_accuracy'])} |",
                  f"| TF-IDF | {int(p2c['tfidf']['frozen_weight'])} | {pct(p2c['tfidf']['frozen_test_ranking']['accuracy'])} | {p2c['tfidf']['frozen_test_ranking']['contrast_pairs_both_correct']}/50 | {pct(p2c['tfidf']['end_to_end_accuracy'])} |",
                  f"| CBOW | {int(p2c['cbow']['frozen_weight'])} | {pct(p2c['cbow']['frozen_test_ranking']['accuracy'])} | {p2c['cbow']['frozen_test_ranking']['contrast_pairs_both_correct']}/50 | {pct(p2c['cbow']['end_to_end_accuracy'])} |",
                  f"| TF-IDF + CBOW | {int(p2c['tfidf_cbow']['frozen_weight'])} | {pct(p2c['tfidf_cbow']['frozen_test_ranking']['accuracy'])} | {p2c['tfidf_cbow']['frozen_test_ranking']['contrast_pairs_both_correct']}/50 | {pct(p2c['tfidf_cbow']['end_to_end_accuracy'])} |"])

    (ROOT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {ROOT / 'report.md'}")


def main():
    data = load_all_data()
    build_report_md(data)
    build_docx(data)


if __name__ == "__main__":
    main()
