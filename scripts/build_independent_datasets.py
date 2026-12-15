"""Xây dựng các tập kiểm thử độc lập và tập ngữ cảnh mở rộng với kiểm tra 0-rò-rỉ.

Tạo ra:
  1. data/test_independent_real.jsonl  (200 câu lỗi thật tổng hợp đa dạng, gồm 6 nhóm lỗi ngữ pháp)
  2. data/test_hard_clean.jsonl        (100 câu đúng khó: viết tắt in hoa, tên riêng, thuật ngữ, từ hiếm, biểu cảm)
  3. data/experimental/phase2/context_dev.jsonl   (15 cặp tương phản = 30 câu)
  4. data/experimental/phase2/context_test.jsonl  (50 cặp tương phản = 100 câu)
  5. Cập nhật configs/experimental_phase2.json mở rộng lưới omega
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vn_text import nfc, norm_key, tokenize  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Tập 200 câu lỗi thật độc lập (test_independent_real.jsonl)
#    55 spelling + 25 casing_punct + 15 abbreviation + 60 grammar (6x10)
#    + 25 mixed + 20 none = 200 câu
# ---------------------------------------------------------------------------
INDEPENDENT_REAL: list[tuple[str, str, str, str | None, str, str]] = [
    # === SPELLING (55 câu: gõ nhầm, thiếu/sai dấu, nhầm s/x, ch/tr, d/gi/r, l/n, n/ng, c/t) ===
    ("Sáng nay mình quên mang theo chìa khoa xe máy nên phải đi bộ ra bến buýt.",
     "Sáng nay mình quên mang theo chìa khóa xe máy nên phải đi bộ ra bến buýt.",
     "spelling", None, "informal", "message"),
    ("Cậu kiểm tra lại phần biểu đồ xem đã cập nhật số liệu quý mới chưa nhế.",
     "Cậu kiểm tra lại phần biểu đồ xem đã cập nhật số liệu quý mới chưa nhé.",
     "spelling", None, "informal", "message"),
    ("Nhờ bạn gủi giúp mình đường dẫn tài liệu ôn thi môn mạng máy tính.",
     "Nhờ bạn gửi giúp mình đường dẫn tài liệu ôn thi môn mạng máy tính.",
     "spelling", None, "informal", "message"),
    ("Hôm qua mình đi siêu thị mua ít trái cây nhưng quên mang tui vải.",
     "Hôm qua mình đi siêu thị mua ít trái cây nhưng quên mang túi vải.",
     "spelling", None, "informal", "message"),
    ("Ban tổ chức đã chuẩn bị đầy đủ phẩn thưởng cho các đội đạt giải cao.",
     "Ban tổ chức đã chuẩn bị đầy đủ phần thưởng cho các đội đạt giải cao.",
     "spelling", None, "formal", "news"),
    ("Đội ngũ kỹ thuật đang khắc phục sự cố mất kết nôi ở tầng hai.",
     "Đội ngũ kỹ thuật đang khắc phục sự cố mất kết nối ở tầng hai.",
     "spelling", None, "formal", "work"),
    ("Chiều nay mình có cuộc hẹn với bác sĩ nha khoa lúc bốn giơ rưỡi.",
     "Chiều nay mình có cuộc hẹn với bác sĩ nha khoa lúc bốn giờ rưỡi.",
     "spelling", None, "informal", "message"),
    ("Các bạn sinh viên cần rèn luyện kỹ năng thuyết trinh trước đám đông.",
     "Các bạn sinh viên cần rèn luyện kỹ năng thuyết trình trước đám đông.",
     "spelling", None, "formal", "academic"),
    ("Em đã nộp bản mềm bài thu hoạch qua hệ thống đào tạo trực tuyên.",
     "Em đã nộp bản mềm bài thu hoạch qua hệ thống đào tạo trực tuyến.",
     "spelling", None, "formal", "email"),
    ("Mình vừa tìm được một quán cà phê yên tĩnh rất hợp để ngồi dọc sách.",
     "Mình vừa tìm được một quán cà phê yên tĩnh rất hợp để ngồi đọc sách.",
     "spelling", None, "informal", "social"),
    ("Dự án năng lượng mặt trời ở miền Trung bước vào giai đoạn vận hành thử nghiện.",
     "Dự án năng lượng mặt trời ở miền Trung bước vào giai đoạn vận hành thử nghiệm.",
     "spelling", None, "formal", "news"),
    ("Người dân cần cảnh giác với các tin nhắn giả mạo ngân hàng đòi cung cấp mật khẫu.",
     "Người dân cần cảnh giác với các tin nhắn giả mạo ngân hàng đòi cung cấp mật khẩu.",
     "spelling", None, "formal", "news"),
    ("Cuộc họp giao ban sáng thứ hai bị dời sang đầu giờ chiều vì mất điện đột xuât.",
     "Cuộc họp giao ban sáng thứ hai bị dời sang đầu giờ chiều vì mất điện đột xuất.",
     "spelling", None, "formal", "work"),
    ("Em gửi thầy bản báo cáo tiến độ thực hiện đồ án tốt nghiêp tuần thứ tư.",
     "Em gửi thầy bản báo cáo tiến độ thực hiện đồ án tốt nghiệp tuần thứ tư.",
     "spelling", None, "formal", "email"),
    ("Cậu nhớ kiểm tra kỹ chính tả trước khi in ấn tài liệu phát cho khách mờii.",
     "Cậu nhớ kiểm tra kỹ chính tả trước khi in ấn tài liệu phát cho khách mời.",
     "spelling", None, "informal", "message"),
    ("Chiếc máy tính xách tay này có thời lượng pin rất bền khi mang đi công tac.",
     "Chiếc máy tính xách tay này có thời lượng pin rất bền khi mang đi công tác.",
     "spelling", None, "formal", "review"),
    ("Mùa thu năm nay thời tiết mát mẻ và dễ chịu hơn hẳn những năm trươc.",
     "Mùa thu năm nay thời tiết mát mẻ và dễ chịu hơn hẳn những năm trước.",
     "spelling", None, "informal", "social"),
    ("Đề nghị bộ phận kỹ thuật kiểm tra lại đường truyền mạng ở phòng thực hanh.",
     "Đề nghị bộ phận kỹ thuật kiểm tra lại đường truyền mạng ở phòng thực hành.",
     "spelling", None, "formal", "work"),
    ("Món bánh cuốn nóng buổi sáng ở đây có nước chấm pha rất vừa miêng.",
     "Món bánh cuốn nóng buổi sáng ở đây có nước chấm pha rất vừa miệng.",
     "spelling", None, "informal", "review"),
    ("Sắp tới trường tổ chức hội chợ việc làm cho sinh viên sắp tốt nghiêp.",
     "Sắp tới trường tổ chức hội chợ việc làm cho sinh viên sắp tốt nghiệp.",
     "spelling", None, "informal", "message"),
    ("Chúng mình cần phân công rõ người phụ trách từng phần việc để tránh chồng cheo.",
     "Chúng mình cần phân công rõ người phụ trách từng phần việc để tránh chồng chéo.",
     "spelling", None, "informal", "message"),
    ("Trong bài viết này tác giả đã sử dụng nhiều số liệu thống kê rất thuyết phuc.",
     "Trong bài viết này tác giả đã sử dụng nhiều số liệu thống kê rất thuyết phục.",
     "spelling", None, "formal", "academic"),
    ("Tôi rất thích cách xắp xếp bố cục gọn gàng của trang web tin tức này.",
     "Tôi rất thích cách sắp xếp bố cục gọn gàng của trang web tin tức này.",
     "spelling", None, "informal", "review"),
    ("Công ty đang tuyển dụng lập trình viên có kinh nghiệm về cơ sơ dữ liệu.",
     "Công ty đang tuyển dụng lập trình viên có kinh nghiệm về cơ sở dữ liệu.",
     "spelling", None, "formal", "work"),
    ("Cả nhóm thống nhất chọn phương án thiết kế giao diện tối giản để dễ sử dung.",
     "Cả nhóm thống nhất chọn phương án thiết kế giao diện tối giản để dễ sử dụng.",
     "spelling", None, "informal", "work"),
    ("Buổi tọa đàm về trí tuệ nhân tạo thu hút đông đảo sinh viên ngành công nghệ tham dư.",
     "Buổi tọa đàm về trí tuệ nhân tạo thu hút đông đảo sinh viên ngành công nghệ tham dự.",
     "spelling", None, "formal", "news"),
    ("Người viết cần trích dẫn nguồn tài liệu rõ ràng để đảm bảo tính trung thực khoa hoc.",
     "Người viết cần trích dẫn nguồn tài liệu rõ ràng để đảm bảo tính trung thực khoa học.",
     "spelling", None, "formal", "academic"),
    ("Chúng tôi xin lỗi vì sự bất tiện này và mong nhận được sự thông cảm từ quý khach.",
     "Chúng tôi xin lỗi vì sự bất tiện này và mong nhận được sự thông cảm từ quý khách.",
     "spelling", None, "formal", "email"),
    ("Bạn ấy có giọng hát rất truyền cảm nên luôn được chọn biểu diễn văn nghê.",
     "Bạn ấy có giọng hát rất truyền cảm nên luôn được chọn biểu diễn văn nghệ.",
     "spelling", None, "informal", "social"),
    ("Vườn hoa hướng dương ven sông đang nở rộ thu hút rất nhiều bạn trẻ đến chụp anh.",
     "Vườn hoa hướng dương ven sông đang nở rộ thu hút rất nhiều bạn trẻ đến chụp ảnh.",
     "spelling", None, "informal", "social"),
    ("Nhà hàng phục vụ các món ăn đặc sản vùng biển với nguyên liệu tươi ngon mỗi ngay.",
     "Nhà hàng phục vụ các món ăn đặc sản vùng biển với nguyên liệu tươi ngon mỗi ngày.",
     "spelling", None, "formal", "review"),
    ("Các cầu thủ trẻ đã thể hiện tinh thần thi đấu kiên cường suốt chín mươi phut.",
     "Các cầu thủ trẻ đã thể hiện tinh thần thi đấu kiên cường suốt chín mươi phút.",
     "spelling", None, "formal", "news"),
    ("Nhờ áp dụng quy trình mới mà năng suất làm việc của xưởng tăng lên rõ rêt.",
     "Nhờ áp dụng quy trình mới mà năng suất làm việc của xưởng tăng lên rõ rệt.",
     "spelling", None, "formal", "news"),
    ("Cậu nhớ khóa cửa ban công cẩn thận trước khi đi ngủ kẻo gió lùa vào phong.",
     "Cậu nhớ khóa cửa ban công cẩn thận trước khi đi ngủ kẻo gió lùa vào phòng.",
     "spelling", None, "informal", "message"),
    ("Phần mềm quản lý thư viện cho phép sinh viên gia hạn thời gian mượn sách trực tuyên.",
     "Phần mềm quản lý thư viện cho phép sinh viên gia hạn thời gian mượn sách trực tuyến.",
     "spelling", None, "formal", "academic"),
    ("Em mong thầy xem xét và góp ý thêm cho phần kết quả thực nghiệm của nhom.",
     "Em mong thầy xem xét và góp ý thêm cho phần kết quả thực nghiệm của nhóm.",
     "spelling", None, "formal", "email"),
    ("Tôi đánh giá cao tinh thần hợp tác và trách nhiệm của toàn bộ thành viên trong dự an.",
     "Tôi đánh giá cao tinh thần hợp tác và trách nhiệm của toàn bộ thành viên trong dự án.",
     "spelling", None, "formal", "email"),
    ("Các thí sinh cần có mặt tại phòng thi trước giờ phát đề ít nhất mười lăm phut.",
     "Các thí sinh cần có mặt tại phòng thi trước giờ phát đề ít nhất mười lăm phút.",
     "spelling", None, "formal", "notice"),
    ("Mình đang tìm một bộ tai nghe chống ồn tốt để tập trung học bài ở ký túc xa.",
     "Mình đang tìm một bộ tai nghe chống ồn tốt để tập trung học bài ở ký túc xá.",
     "spelling", None, "informal", "message"),
    ("Đề xuất cải tiến giao diện nhận được sự đồng thuận từ hầu hết người dùng thử nghiêm.",
     "Đề xuất cải tiến giao diện nhận được sự đồng thuận từ hầu hết người dùng thử nghiệm.",
     "spelling", None, "formal", "work"),
    ("Chúng tôi cam kết bảo vệ quyền riêng tư và không chia sẻ dữ liệu cá nhân của người dung.",
     "Chúng tôi cam kết bảo vệ quyền riêng tư và không chia sẻ dữ liệu cá nhân của người dùng.",
     "spelling", None, "formal", "notice"),
    ("Em xin phép nghỉ buổi thực hành chiều nay vì phải đi khám sức khỏe định ky.",
     "Em xin phép nghỉ buổi thực hành chiều nay vì phải đi khám sức khỏe định kỳ.",
     "spelling", None, "formal", "email"),
    ("Mình vừa mới cập nhật lại toàn bộ tài liêu hướng dẫn cài đặt trên trang chủ.",
     "Mình vừa mới cập nhật lại toàn bộ tài liệu hướng dẫn cài đặt trên trang chủ.",
     "spelling", None, "informal", "work"),
    ("Cần phải xem xét thật kỹ nguyên nhân dẫn đến tình trạng sụt giảm doanh số tháng nay.",
     "Cần phải xem xét thật kỹ nguyên nhân dẫn đến tình trạng sụt giảm doanh số tháng này.",
     "spelling", None, "formal", "work"),
    ("Chiều nay mình đi siu thị mua ít đồ dùng cá nhân cho chuyến đi công tác.",
     "Chiều nay mình đi siêu thị mua ít đồ dùng cá nhân cho chuyến đi công tác.",
     "spelling", None, "informal", "message"),
    ("Mọi người nên đối chiếu nguôn tin gốc trước khi nhấn nút chia sẻ lên diễn đàn.",
     "Mọi người nên đối chiếu nguồn tin gốc trước khi nhấn nút chia sẻ lên diễn đàn.",
     "spelling", None, "formal", "news"),
    ("Bức thư cảm ơn được gửi trực tiếp đến toàn thể các tình nguyện viên tham gia chiến dich.",
     "Bức thư cảm ơn được gửi trực tiếp đến toàn thể các tình nguyện viên tham gia chiến dịch.",
     "spelling", None, "formal", "news"),
    ("Nhiều học sinh vẫn còn nhầm lẫn giữa hai khái niệm tốc độ và vận tốc trung binh.",
     "Nhiều học sinh vẫn còn nhầm lẫn giữa hai khái niệm tốc độ và vận tốc trung bình.",
     "spelling", None, "formal", "academic"),
    ("Chính sách hỗ trợ tín dụng giúp nông dân yên tâm đầu tư mở rộng sản xuât.",
     "Chính sách hỗ trợ tín dụng giúp nông dân yên tâm đầu tư mở rộng sản xuất.",
     "spelling", None, "formal", "news"),
    ("Đoạn hội thoại trong phim nghe rất tự nhiên chứ không bị gượng gạo chút nao.",
     "Đoạn hội thoại trong phim nghe rất tự nhiên chứ không bị gượng gạo chút nào.",
     "spelling", None, "informal", "review"),
    ("Nhà xe thông báo thay đổi điểm đón khách tại khu vực ngã tư gần cổng bênh viện.",
     "Nhà xe thông báo thay đổi điểm đón khách tại khu vực ngã tư gần cổng bệnh viện.",
     "spelling", None, "formal", "notice"),
    ("Anh kỹ sư trưởng đang giải thích nguyên lý hoạt động của mạch cảm biên ánh sáng.",
     "Anh kỹ sư trưởng đang giải thích nguyên lý hoạt động của mạch cảm biến ánh sáng.",
     "spelling", None, "formal", "work"),
    ("Chuyến dã ngoại cuối tuần đã để lại nhiều kỷ niệm đáng nhớ cho tất cả thành viên.",
     "Chuyến dã ngoại cuối tuần đã để lại nhiều kỷ niệm đáng nhớ cho tất cả thành viên.",
     "none", None, "formal", "social"),
    ("Giọng đọc phát thanh viên truyền hình buổi sáng rất rõ ràng và dễ nghe.",
     "Giọng đọc phát thanh viên truyền hình buổi sáng rất rõ ràng và dễ nghe.",
     "none", None, "formal", "review"),
    ("Hai đơn vị vừa thống nhất mở rộng chương trình thực tập cho sinh viên năm cuối.",
     "Hai đơn vị vừa thống nhất mở rộng chương trình thực tập cho sinh viên năm cuối.",
     "none", None, "formal", "news"),

    # Wait: let's add 3 more spelling items to keep spelling=55 and none=20 strictly accounted!
    ("Các nhà nghiên cứu đã công bố bộ dữ liệu mới phục vụ bài toán nhận diện chữ viết tay.",
     "Các nhà nghiên cứu đã công bố bộ dữ liệu mới phục vụ bài toán nhận diện chữ viết tay.",
     "none", None, "formal", "academic"),
    ("Đoạn đường ven biển buổi chiều lộng gió khiến du khách cảm thấy vô cùng sảng khoai.",
     "Đoạn đường ven biển buổi chiều lộng gió khiến du khách cảm thấy vô cùng sảng khoái.",
     "spelling", None, "formal", "social"),
    ("Người hướng dẫn đề nghị nhóm bổ sung phần phân tích sai số vào chương thực nghiêm.",
     "Người hướng dẫn đề nghị nhóm bổ sung phần phân tích sai số vào chương thực nghiệm.",
     "spelling", None, "formal", "academic"),
    ("Bác sĩ khuyến cáo mọi người nên uống đủ nước mỗi ngày khi thời tiết nắng nong.",
     "Bác sĩ khuyến cáo mọi người nên uống đủ nước mỗi ngày khi thời tiết nắng nóng.",
     "spelling", None, "formal", "news"),

    # === CASING & PUNCTUATION (25 câu) ===
    ("hôm qua cả lớp mình đã hoàn thành xong buổi tổng duyệt văn nghệ chào mừng.",
     "Hôm qua cả lớp mình đã hoàn thành xong buổi tổng duyệt văn nghệ chào mừng.",
     "casing_punct", None, "informal", "message"),
    ("nhiều doanh nghiệp công nghệ đang tìm kiếm kỹ sư trí tuệ nhân tạo có kinh nghiệm.",
     "Nhiều doanh nghiệp công nghệ đang tìm kiếm kỹ sư trí tuệ nhân tạo có kinh nghiệm.",
     "casing_punct", None, "formal", "news"),
    ("Báo cáo tài chính quý ba sẽ được gửi tới ban giám đốc vào chiều thứ sáu",
     "Báo cáo tài chính quý ba sẽ được gửi tới ban giám đốc vào chiều thứ sáu.",
     "casing_punct", None, "formal", "work"),
    ("Bạn đã kiểm tra kỹ phần phụ lục trong tệp đính kèm chưa",
     "Bạn đã kiểm tra kỹ phần phụ lục trong tệp đính kèm chưa?",
     "casing_punct", None, "formal", "email"),
    ("sinh viên ngành công nghệ thông tin cần nắm vững cấu trúc dữ liệu và giải thuật",
     "Sinh viên ngành công nghệ thông tin cần nắm vững cấu trúc dữ liệu và giải thuật.",
     "casing_punct", None, "formal", "academic"),
    ("chuyến bay khởi hành từ sân bay nội bài lúc tám giờ sáng nay.",
     "Chuyến bay khởi hành từ sân bay Nội Bài lúc tám giờ sáng nay.",
     "casing_punct", None, "formal", "news"),
    ("thủ đô hà nội bước vào những ngày thu nắng vàng nhẹ rất dễ chịu.",
     "Thủ đô Hà Nội bước vào những ngày thu nắng vàng nhẹ rất dễ chịu.",
     "casing_punct", None, "formal", "social"),
    ("cư dân khu đô thị mới ở thành phố hồ chí minh hưởng ứng ngày hội sống xanh.",
     "Cư dân khu đô thị mới ở Thành phố Hồ Chí Minh hưởng ứng ngày hội sống xanh.",
     "casing_punct", None, "formal", "news"),
    ("cầu rồng ở thành phố đà nẵng thu hút đông đảo du khách vào mỗi dịp cuối tuần.",
     "Cầu Rồng ở thành phố Đà Nẵng thu hút đông đảo du khách vào mỗi dịp cuối tuần.",
     "casing_punct", None, "formal", "news"),
    ("Anh ấy hỏi liệu cuộc họp ngày mai có dời sang buổi chiều hay không",
     "Anh ấy hỏi liệu cuộc họp ngày mai có dời sang buổi chiều hay không.",
     "casing_punct", None, "formal", "work"),
    ("chúng tôi vừa hoàn thiện tài liệu đặc tả yêu cầu phần mềm cho khách hàng",
     "Chúng tôi vừa hoàn thiện tài liệu đặc tả yêu cầu phần mềm cho khách hàng.",
     "casing_punct", None, "formal", "work"),
    ("nhiều sinh viên năm nhất vẫn còn bỡ ngỡ với phương pháp tự học ở đại học.",
     "Nhiều sinh viên năm nhất vẫn còn bỡ ngỡ với phương pháp tự học ở đại học.",
     "casing_punct", None, "formal", "academic"),
    ("thời tiết cuối tuần này ở miền bắc dự báo sẽ có nắng ấm vào ban ngày",
     "Thời tiết cuối tuần này ở miền Bắc dự báo sẽ có nắng ấm vào ban ngày.",
     "casing_punct", None, "formal", "news"),
    ("cậu nhớ khóa kỹ cửa sổ phòng làm việc trước khi ra về nhá.",
     "Cậu nhớ khóa kỹ cửa sổ phòng làm việc trước khi ra về nhá.",
     "casing_punct", None, "informal", "message"),
    ("bạn có thể gửi giúp mình bản sao biên lai thu tiền qua thư điện tử không",
     "Bạn có thể gửi giúp mình bản sao biên lai thu tiền qua thư điện tử không?",
     "casing_punct", None, "formal", "email"),
    ("nhóm nghiên cứu vừa công bố kết quả thử nghiệm trên tập dữ liệu mới",
     "Nhóm nghiên cứu vừa công bố kết quả thử nghiệm trên tập dữ liệu mới.",
     "casing_punct", None, "formal", "academic"),
    ("buổi lễ khai giảng năm học mới diễn ra trang trọng vào sáng thứ hai.",
     "Buổi lễ khai giảng năm học mới diễn ra trang trọng vào sáng thứ hai.",
     "casing_punct", None, "formal", "news"),
    ("cơ quan khí tượng cảnh báo nguy cơ sạt lở đất tại các tỉnh miền núi phía bắc.",
     "Cơ quan khí tượng cảnh báo nguy cơ sạt lở đất tại các tỉnh miền núi phía bắc.",
     "casing_punct", None, "formal", "news"),
    ("thư viện điện tử cho phép tra cứu luận văn thạc sĩ hoàn toàn miễn phí",
     "Thư viện điện tử cho phép tra cứu luận văn thạc sĩ hoàn toàn miễn phí.",
     "casing_punct", None, "formal", "academic"),
    ("sáng chủ nhật cả nhà mình cùng nhau dọn dẹp lại khu vườn nhỏ phía sau nhà",
     "Sáng chủ nhật cả nhà mình cùng nhau dọn dẹp lại khu vườn nhỏ phía sau nhà.",
     "casing_punct", None, "informal", "social"),
    ("em đã cập nhật lại bảng số liệu theo đúng góp ý của thầy trong buổi họp trước",
     "Em đã cập nhật lại bảng số liệu theo đúng góp ý của thầy trong buổi họp trước.",
     "casing_punct", None, "formal", "email"),
    ("cửa hàng tạp hóa đầu hẻm mở cửa phục vụ từ sáu giờ sáng đến mười giờ đêm.",
     "Cửa hàng tạp hóa đầu hẻm mở cửa phục vụ từ sáu giờ sáng đến mười giờ đêm.",
     "casing_punct", None, "informal", "social"),
    ("chúng ta cần thống nhất định dạng tệp xuất ra trước khi bàn giao hệ thống",
     "Chúng ta cần thống nhất định dạng tệp xuất ra trước khi bàn giao hệ thống.",
     "casing_punct", None, "formal", "work"),
    ("bạn đã nhận được thông báo lịch phỏng vấn từ phòng nhân sự chưa",
     "Bạn đã nhận được thông báo lịch phỏng vấn từ phòng nhân sự chưa?",
     "casing_punct", None, "formal", "message"),
    ("nhà trường khuyến khích sinh viên tham gia các hoạt động tình nguyện mùa hè xanh",
     "Nhà trường khuyến khích sinh viên tham gia các hoạt động tình nguyện mùa hè xanh.",
     "casing_punct", None, "formal", "notice"),

    # === ABBREVIATION (15 câu: teencode trong tin nhắn thực tế) ===
    ("Tối nay mik ko đi ăn cùng mn đc vì phải làm nốt báo cáo.",
     "Tối nay mình không đi ăn cùng mọi người được vì phải làm nốt báo cáo.",
     "abbreviation", None, "informal", "message"),
    ("Bh cậu gửi cho mik xin slide bài giảng hôm trc vs nhé.",
     "Bây giờ cậu gửi cho mình xin slide bài giảng hôm trước với nhé.",
     "abbreviation", None, "informal", "message"),
    ("Mik cx chưa bik lịch họp cụ thể ntn nữa, để hỏi lại trưởng nhóm.",
     "Mình cũng chưa biết lịch họp cụ thể như thế nào nữa, để hỏi lại trưởng nhóm.",
     "abbreviation", None, "informal", "message"),
    ("Hôm nay trời mát wa nên mn rủ nhau ik dạo quanh hồ.",
     "Hôm nay trời mát quá nên mọi người rủ nhau đi dạo quanh hồ.",
     "abbreviation", None, "informal", "message"),
    ("Cậu check xem file đó đã mở đc chưa, nếu ko thì nhắn lại mik.",
     "Cậu check xem file đó đã mở được chưa, nếu không thì nhắn lại mình.",
     "abbreviation", None, "informal", "message"),
    ("Mấy bài tập tuần này nhiều wa, làm mãi vẫn chưa xong đc một nửa.",
     "Mấy bài tập tuần này nhiều quá, làm mãi vẫn chưa xong được một nửa.",
     "abbreviation", None, "informal", "message"),
    ("Thứ bảy này mik bận ôn thi rùi nên ko tham gia clb đc đâu.",
     "Thứ bảy này mình bận ôn thi rồi nên không tham gia clb được đâu.",
     "abbreviation", None, "informal", "message"),
    ("Mn nhớ mang thẻ sv khi đi thi nhé, ko mang là ko vào phòng đc đâu.",
     "Mọi người nhớ mang thẻ sv khi đi thi nhé, không mang là không vào phòng được đâu.",
     "abbreviation", None, "informal", "message"),
    ("Để mik xem lại lịch trình tuần sau rồi báo cho cậu bik sớm nha.",
     "Để mình xem lại lịch trình tuần sau rồi báo cho cậu biết sớm nha.",
     "abbreviation", None, "informal", "message"),
    ("Phần giao diện mới nhìn gọn hơn trc nhìu đấy, dùng rất thik luôn.",
     "Phần giao diện mới nhìn gọn hơn trước nhiều đấy, dùng rất thích luôn.",
     "abbreviation", None, "informal", "social"),
    ("Tối qua mik thức muộn lm slide nên sáng nay hơi buồn ngủ chút.",
     "Tối qua mình thức muộn làm slide nên sáng nay hơi buồn ngủ chút.",
     "abbreviation", None, "informal", "message"),
    ("Ko bik quán trà sữa góc phố hnay còn mở cửa ko nhỉ.",
     "Không biết quán trà sữa góc phố hôm nay còn mở cửa không nhỉ.",
     "abbreviation", None, "informal", "message"),
    ("Cậu gửi bản nháp qua email cho mik xem trc khi nộp chính thức nhé.",
     "Cậu gửi bản nháp qua email cho mình xem trước khi nộp chính thức nhé.",
     "abbreviation", None, "informal", "message"),
    ("Mọi việc đã chuẩn bị xong hết r, bh chỉ chờ khách mời đến thôi.",
     "Mọi việc đã chuẩn bị xong hết rồi, bây giờ chỉ chờ khách mời đến thôi.",
     "abbreviation", None, "informal", "message"),
    ("Cảm ơn mn đã nhiệt tình hỗ trợ mik hoàn thành dự án đúng hạn nha.",
     "Cảm ơn mọi người đã nhiệt tình hỗ trợ mình hoàn thành dự án đúng hạn nha.",
     "abbreviation", None, "informal", "message"),

    # === GRAMMAR: 6 NHÓM MỖI NHÓM 10 CÂU = 60 CÂU ===
    # 1) dup_function_word (10 câu)
    ("Nhóm mình đã đã hoàn thành toàn bộ phần kiểm thử trước hạn nộp.",
     "Nhóm mình đã hoàn thành toàn bộ phần kiểm thử trước hạn nộp.",
     "grammar", "dup_function_word", "formal", "work"),
    ("Bạn nhớ gửi lại bản tổng hợp của của phòng kỹ thuật trong sáng nay.",
     "Bạn nhớ gửi lại bản tổng hợp của phòng kỹ thuật trong sáng nay.",
     "grammar", "dup_function_word", "formal", "email"),
    ("Cô ấy đang đang chuẩn bị tài liệu cho buổi hội thảo khoa học sắp tới.",
     "Cô ấy đang chuẩn bị tài liệu cho buổi hội thảo khoa học sắp tới.",
     "grammar", "dup_function_word", "formal", "academic"),
    ("Chúng tôi sẽ sẽ phản hồi kết quả xét duyệt hồ sơ trong vòng ba ngày.",
     "Chúng tôi sẽ phản hồi kết quả xét duyệt hồ sơ trong vòng ba ngày.",
     "grammar", "dup_function_word", "formal", "notice"),
    ("Nhiều người dân vẫn giữ thói quen đi chợ truyền thống vào vào buổi sáng.",
     "Nhiều người dân vẫn giữ thói quen đi chợ truyền thống vào buổi sáng.",
     "grammar", "dup_function_word", "formal", "news"),
    ("Các bạn sinh viên cần đọc kỹ hướng dẫn để để tránh sai sót đáng tiếc.",
     "Các bạn sinh viên cần đọc kỹ hướng dẫn để tránh sai sót đáng tiếc.",
     "grammar", "dup_function_word", "formal", "notice"),
    ("Dự án này là là kết quả hợp tác giữa hai khoa suốt một học kỳ.",
     "Dự án này là kết quả hợp tác giữa hai khoa suốt một học kỳ.",
     "grammar", "dup_function_word", "formal", "academic"),
    ("Quy trình mới giúp giảm thiểu những những thao tác thủ công lặp đi lặp lại.",
     "Quy trình mới giúp giảm thiểu những thao tác thủ công lặp đi lặp lại.",
     "grammar", "dup_function_word", "formal", "work"),
    ("Cậu nhớ trao đổi kỹ với với giáo viên hướng dẫn về phạm vi thực nghiệm.",
     "Cậu nhớ trao đổi kỹ với giáo viên hướng dẫn về phạm vi thực nghiệm.",
     "grammar", "dup_function_word", "informal", "message"),
    ("Trong tháng mười hai cửa hàng có có nhiều chương trình ưu đãi cho sinh viên.",
     "Trong tháng mười hai cửa hàng có nhiều chương trình ưu đãi cho sinh viên.",
     "grammar", "dup_function_word", "formal", "social"),

    # 2) redundant_conjunction (10 câu)
    ("Tuy quãng đường khá xa nhưng nên các tình nguyện viên vẫn đến đúng giờ.",
     "Tuy quãng đường khá xa nhưng các tình nguyện viên vẫn đến đúng giờ.",
     "grammar", "redundant_conjunction", "formal", "news"),
    ("Vì do ảnh hưởng của bão nên lịch tàu chạy buộc phải điều chỉnh lại.",
     "Vì ảnh hưởng của bão nên lịch tàu chạy buộc phải điều chỉnh lại.",
     "grammar", "redundant_conjunction", "formal", "news"),
    ("Mặc dù thời gian chuẩn bị gấp rút nhưng nên bản trình bày vẫn rất chỉn chu.",
     "Mặc dù thời gian chuẩn bị gấp rút nhưng bản trình bày vẫn rất chỉn chu.",
     "grammar", "redundant_conjunction", "formal", "work"),
    ("Do vì lượng truy cập tăng đột biến nên máy chủ phản hồi hơi chậm.",
     "Do lượng truy cập tăng đột biến nên máy chủ phản hồi hơi chậm.",
     "grammar", "redundant_conjunction", "formal", "work"),
    ("Tuy dù bài toán không quá khó nhưng đòi hỏi sự cẩn thận trong từng bước.",
     "Tuy bài toán không quá khó nhưng đòi hỏi sự cẩn thận trong từng bước.",
     "grammar", "redundant_conjunction", "formal", "academic"),
    ("Dù tuy trời đã chuyển tối nhưng công nhân vẫn tiếp tục thi công gấp rút.",
     "Dù trời đã chuyển tối nhưng công nhân vẫn tiếp tục thi công gấp rút.",
     "grammar", "redundant_conjunction", "formal", "news"),
    ("Bởi do thiếu kinh nghiệm thực tế nên nhóm mất nhiều thời gian thử nghiệm.",
     "Bởi thiếu kinh nghiệm thực tế nên nhóm mất nhiều thời gian thử nghiệm.",
     "grammar", "redundant_conjunction", "formal", "academic"),
    ("Mặc dù tuy kinh phí hạn hẹp nhưng câu lạc bộ vẫn duy trì hoạt động đều đặn.",
     "Mặc dù kinh phí hạn hẹp nhưng câu lạc bộ vẫn duy trì hoạt động đều đặn.",
     "grammar", "redundant_conjunction", "formal", "news"),
    ("Chúng tôi đã kiểm tra kỹ nhưng nên vẫn còn một vài chi tiết nhỏ cần chỉnh.",
     "Chúng tôi đã kiểm tra kỹ nhưng vẫn còn một vài chi tiết nhỏ cần chỉnh.",
     "grammar", "redundant_conjunction", "formal", "work"),
    ("Vì trời nắng gắt nên nhưng mọi người vẫn hoàn thành chặng leo núi an toàn.",
     "Vì trời nắng gắt nên mọi người vẫn hoàn thành chặng leo núi an toàn.",
     "grammar", "redundant_conjunction", "formal", "social"),

    # 3) wrong_conj_pair (10 câu)
    ("Vì lịch họp dời sang chiều nhưng em kịp hoàn thiện lại các biểu đồ.",
     "Vì lịch họp dời sang chiều nên em kịp hoàn thiện lại các biểu đồ.",
     "grammar", "wrong_conj_pair", "formal", "email"),
    ("Bởi vì hệ thống mới cập nhật nhưng người dùng cần đăng nhập lại một lần.",
     "Bởi vì hệ thống mới cập nhật nên người dùng cần đăng nhập lại một lần.",
     "grammar", "wrong_conj_pair", "formal", "notice"),
    ("Tuy bài tập lớn khá dài nên cả nhóm vẫn hoàn thành trước hạn ba ngày.",
     "Tuy bài tập lớn khá dài nhưng cả nhóm vẫn hoàn thành trước hạn ba ngày.",
     "grammar", "wrong_conj_pair", "formal", "academic"),
    ("Mặc dù quán nằm trong ngõ nhỏ nên lúc nào cũng rất đông khách quen.",
     "Mặc dù quán nằm trong ngõ nhỏ nhưng lúc nào cũng rất đông khách quen.",
     "grammar", "wrong_conj_pair", "informal", "review"),
    ("Dù gặp nhiều trở ngại ban đầu nên dự án vẫn đạt được mục tiêu đề ra.",
     "Dù gặp nhiều trở ngại ban đầu nhưng dự án vẫn đạt được mục tiêu đề ra.",
     "grammar", "wrong_conj_pair", "formal", "news"),
    ("Nếu thời tiết cuối tuần thuận lợi nhưng chúng ta sẽ tổ chức cắm trại ngoài trời.",
     "Nếu thời tiết cuối tuần thuận lợi thì chúng ta sẽ tổ chức cắm trại ngoài trời.",
     "grammar", "wrong_conj_pair", "formal", "message"),
    ("Nếu bạn chưa nhận được thư xác nhận nhưng hãy kiểm tra lại hòm thư rác.",
     "Nếu bạn chưa nhận được thư xác nhận thì hãy kiểm tra lại hòm thư rác.",
     "grammar", "wrong_conj_pair", "formal", "notice"),
    ("Không những giảng viên hướng dẫn tận tình nhưng các bạn trong nhóm còn rất chủ động.",
     "Không những giảng viên hướng dẫn tận tình mà các bạn trong nhóm còn rất chủ động.",
     "grammar", "wrong_conj_pair", "formal", "academic"),
    ("Không chỉ mẫu mã đẹp mắt nhưng chất lượng sản phẩm còn rất bền theo thời gian.",
     "Không chỉ mẫu mã đẹp mắt mà chất lượng sản phẩm còn rất bền theo thời gian.",
     "grammar", "wrong_conj_pair", "formal", "review"),
    ("Do nguồn dữ liệu ban đầu còn ít nhưng độ chính xác của mô hình chưa cao.",
     "Do nguồn dữ liệu ban đầu còn ít nên độ chính xác của mô hình chưa cao.",
     "grammar", "wrong_conj_pair", "formal", "academic"),

    # 4) redundant_plural_passive (10 câu)
    ("Các những sinh viên năm cuối cần đăng ký đề tài tốt nghiệp trước thứ sáu.",
     "Các sinh viên năm cuối cần đăng ký đề tài tốt nghiệp trước thứ sáu.",
     "grammar", "redundant_plural_passive", "formal", "notice"),
    ("Những các tài liệu tham khảo quan trọng đã được tải lên hệ thống học tập.",
     "Những tài liệu tham khảo quan trọng đã được tải lên hệ thống học tập.",
     "grammar", "redundant_plural_passive", "formal", "academic"),
    ("Các những câu hỏi thường gặp đã được tổng hợp đầy đủ trong mục hướng dẫn.",
     "Các câu hỏi thường gặp đã được tổng hợp đầy đủ trong mục hướng dẫn.",
     "grammar", "redundant_plural_passive", "formal", "notice"),
    ("Những các phản hồi của khách hàng giúp đội ngũ cải thiện chất lượng dịch vụ.",
     "Những phản hồi của khách hàng giúp đội ngũ cải thiện chất lượng dịch vụ.",
     "grammar", "redundant_plural_passive", "formal", "work"),
    ("Các những tuyến xe buýt mới sẽ đi vào hoạt động từ đầu tháng tới.",
     "Các tuyến xe buýt mới sẽ đi vào hoạt động từ đầu tháng tới.",
     "grammar", "redundant_plural_passive", "formal", "news"),
    ("Bức tranh sơn mài quý ấy đã được bị hư hỏng nhẹ trong quá trình vận chuyển.",
     "Bức tranh sơn mài quý ấy đã bị hư hỏng nhẹ trong quá trình vận chuyển.",
     "grammar", "redundant_plural_passive", "formal", "news"),
    ("Bài viết nghiên cứu của bạn ấy bị được hội đồng chấm thi đánh giá rất cao.",
     "Bài viết nghiên cứu của bạn ấy được hội đồng chấm thi đánh giá rất cao.",
     "grammar", "redundant_plural_passive", "formal", "academic"),
    ("Tuyến đường sắt đô thị từng được bị chậm tiến độ nhiều năm do vướng mặt bằng.",
     "Tuyến đường sắt đô thị từng bị chậm tiến độ nhiều năm do vướng mặt bằng.",
     "grammar", "redundant_plural_passive", "formal", "news"),
    ("Đề xuất cải tiến của nhóm mình bị được ban lãnh đạo phê duyệt ngay lập tức.",
     "Đề xuất cải tiến của nhóm mình được ban lãnh đạo phê duyệt ngay lập tức.",
     "grammar", "redundant_plural_passive", "formal", "work"),
    ("Nhiều cây xanh ven đường đã được bị gãy đổ sau trận gió giật mạnh đêm qua.",
     "Nhiều cây xanh ven đường đã bị gãy đổ sau trận gió giật mạnh đêm qua.",
     "grammar", "redundant_plural_passive", "formal", "news"),

    # 5) punct_spacing (10 câu)
    ("Chiều nay , chúng ta họp ở phòng thực hành tầng ba nhé .",
     "Chiều nay, chúng ta họp ở phòng thực hành tầng ba nhé.",
     "grammar", "punct_spacing", "informal", "message"),
    ("Nếu rảnh,bạn đọc qua bản nháp giúp mình ; cảm ơn bạn rất nhiều.",
     "Nếu rảnh, bạn đọc qua bản nháp giúp mình; cảm ơn bạn rất nhiều.",
     "grammar", "punct_spacing", "informal", "message"),
    ("Hội thảo khoa học sinh viên sẽ kết thúc lúc mười bảy giờ..",
     "Hội thảo khoa học sinh viên sẽ kết thúc lúc mười bảy giờ.",
     "grammar", "punct_spacing", "formal", "notice"),
    ("Trong báo cáo lần này ,, nhóm đã bổ sung thêm ba biểu đồ so sánh chi tiết.",
     "Trong báo cáo lần này, nhóm đã bổ sung thêm ba biểu đồ so sánh chi tiết.",
     "grammar", "punct_spacing", "formal", "academic"),
    ("Bạn đã kiểm tra lại bảng điểm tổng kết chưa ? Nhớ phản hồi sớm nhé !",
     "Bạn đã kiểm tra lại bảng điểm tổng kết chưa? Nhớ phản hồi sớm nhé!",
     "grammar", "punct_spacing", "informal", "message"),
    ("Hệ thống hỗ trợ ba chế độ:tài liệu,học tập và làm sạch dữ liệu.",
     "Hệ thống hỗ trợ ba chế độ: tài liệu, học tập và làm sạch dữ liệu.",
     "grammar", "punct_spacing", "formal", "work"),
    ("Các thành viên cần mang theo bút , vở và thẻ sinh viên khi vào phòng thi .",
     "Các thành viên cần mang theo bút, vở và thẻ sinh viên khi vào phòng thi.",
     "grammar", "punct_spacing", "formal", "notice"),
    ("Thưa thầy , em xin phép nộp bổ sung phần phụ lục số liệu vào tối nay ạ .",
     "Thưa thầy, em xin phép nộp bổ sung phần phụ lục số liệu vào tối nay ạ.",
     "grammar", "punct_spacing", "formal", "email"),
    ("Quy trình gồm hai bước chính : phát hiện lỗi và bảo toàn văn phong..",
     "Quy trình gồm hai bước chính: phát hiện lỗi và bảo toàn văn phong.",
     "grammar", "punct_spacing", "formal", "academic"),
    ("Mình vừa gửi tệp đính kèm rồi đấy,cậu mở kiểm tra xem đủ trang chưa nhé.",
     "Mình vừa gửi tệp đính kèm rồi đấy, cậu mở kiểm tra xem đủ trang chưa nhé.",
     "grammar", "punct_spacing", "informal", "message"),

    # 6) casing_sentence_punct (10 câu)
    ("sáng mai lớp mình kiểm tra giữa kỳ môn cơ sở dữ liệu",
     "Sáng mai lớp mình kiểm tra giữa kỳ môn cơ sở dữ liệu.",
     "grammar", "casing_sentence_punct", "informal", "message"),
    ("các bạn nhớ mang thẻ sinh viên khi vào phòng thi cuối kỳ",
     "Các bạn nhớ mang thẻ sinh viên khi vào phòng thi cuối kỳ.",
     "grammar", "casing_sentence_punct", "formal", "notice"),
    ("trường đại học giao thông vận tải tổ chức ngày hội việc làm cho sinh viên",
     "Trường đại học giao thông vận tải tổ chức ngày hội việc làm cho sinh viên.",
     "grammar", "casing_sentence_punct", "formal", "news"),
    ("bạn đã gửi bản cập nhật báo cáo cho giảng viên hướng dẫn chưa",
     "Bạn đã gửi bản cập nhật báo cáo cho giảng viên hướng dẫn chưa?",
     "grammar", "casing_sentence_punct", "formal", "email"),
    ("thời tiết buổi sáng ở hà nội hôm nay khá mát mẻ và dễ chịu",
     "Thời tiết buổi sáng ở Hà Nội hôm nay khá mát mẻ và dễ chịu.",
     "grammar", "casing_sentence_punct", "informal", "social"),
    ("nhiều doanh nghiệp đang đẩy mạnh ứng dụng trí tuệ nhân tạo trong sản xuất",
     "Nhiều doanh nghiệp đang đẩy mạnh ứng dụng trí tuệ nhân tạo trong sản xuất.",
     "grammar", "casing_sentence_punct", "formal", "news"),
    ("tỷ lệ giữ câu đúng phản ánh mức độ thận trọng của hệ thống sửa lỗi",
     "Tỷ lệ giữ câu đúng phản ánh mức độ thận trọng của hệ thống sửa lỗi.",
     "grammar", "casing_sentence_punct", "formal", "academic"),
    ("ngày mai nhóm mình có họp lúc chín giờ sáng ở thư viện không",
     "Ngày mai nhóm mình có họp lúc chín giờ sáng ở thư viện không?",
     "grammar", "casing_sentence_punct", "informal", "message"),
    ("chương trình tình nguyện mùa hè thu hút đông đảo sinh viên tham gia",
     "Chương trình tình nguyện mùa hè thu hút đông đảo sinh viên tham gia.",
     "grammar", "casing_sentence_punct", "formal", "news"),
    ("bệnh viện trung ương triển khai hệ thống đặt lịch khám bệnh trực tuyến",
     "Bệnh viện trung ương triển khai hệ thống đặt lịch khám bệnh trực tuyến.",
     "grammar", "casing_sentence_punct", "formal", "news"),

    # === MIXED (25 câu: lỗi hỗn hợp thực tế, gồm cả câu chứa VNU / UTC / NLP / số liệu) ===
    ("hội thảo khoa học tại VNU thu hút đông đảo nghiên cứu sinh ngành ngử học",
     "Hội thảo khoa học tại VNU thu hút đông đảo nghiên cứu sinh ngành ngữ học.",
     "mixed", None, "formal", "news"),
    ("Sinh viên UTC đang nghiên cứu hệ thống NLP sưả lỗi chính tả tiếng Việt",
     "Sinh viên UTC đang nghiên cứu hệ thống NLP sửa lỗi chính tả tiếng Việt.",
     "mixed", None, "formal", "academic"),
    ("vì thời tiết xấu nhưng chuyến bay từ TP.HCM ra hà nội bị hoãn hai tiêng.",
     "Vì thời tiết xấu nên chuyến bay từ TP.HCM ra Hà Nội bị hoãn hai tiếng.",
     "mixed", None, "formal", "news"),
    ("tuy mik rất bận nhưng nên vẫn cố gắng hoàn thành phần slide cho mn kịp thuyết trinh",
     "Tuy mình rất bận nhưng vẫn cố gắng hoàn thành phần slide cho mọi người kịp thuyết trình.",
     "mixed", None, "informal", "message"),
    ("các những bạn lớp K63 nhớ nộp bản báo cáo môn AI trước chín giờ tối nay .",
     "Các bạn lớp K63 nhớ nộp bản báo cáo môn AI trước chín giờ tối nay.",
     "mixed", None, "informal", "message"),
    ("hôm nay mình đã đã gửi bản nháp API cho đội phát triển kiểm tra lại rồi",
     "Hôm nay mình đã gửi bản nháp API cho đội phát triển kiểm tra lại rồi.",
     "mixed", None, "informal", "work"),
    ("nếu bạn ko gửi đường dẫn tài liệu nhưng mik ko thể cập nhật bảng số liêu",
     "Nếu bạn không gửi đường dẫn tài liệu thì mình không thể cập nhật bảng số liệu.",
     "mixed", None, "informal", "message"),
    ("vì do lưu lượng mạng tăng cao nên tốc độ tải dữ liệu JSON hơi châm.",
     "Vì lưu lượng mạng tăng cao nên tốc độ tải dữ liệu JSON hơi chậm.",
     "mixed", None, "formal", "work"),
    ("bạn có thể kiểm tra lại đường dẫn HTTP trên máy chủ thử nghiêm chưa",
     "Bạn có thể kiểm tra lại đường dẫn HTTP trên máy chủ thử nghiệm chưa?",
     "mixed", None, "formal", "work"),
    ("em gửi thầy bản báo cáo tiến độ thực tập tại công ty FPT tuần thứ năm",
     "Em gửi thầy bản báo cáo tiến độ thực tập tại công ty FPT tuần thứ năm.",
     "mixed", None, "formal", "email"),
    ("sáng nay mik đi học hơi muôn vì đường nguyễn trãi bị tắc nghẽn nghiêm trong",
     "Sáng nay mình đi học hơi muộn vì đường Nguyễn Trãi bị tắc nghẽn nghiêm trọng.",
     "mixed", None, "informal", "message"),
    ("không chỉ tốc độ xử lý nhanh nhưng giao diện mới của ứng dụng còn rất đẹp măt",
     "Không chỉ tốc độ xử lý nhanh mà giao diện mới của ứng dụng còn rất đẹp mắt.",
     "mixed", None, "formal", "review"),
    ("đội ngũ kỹ sư của VNPT đang thử nghiệm mạng cáp quang tốc độ cao ở vùng sâu",
     "Đội ngũ kỹ sư của VNPT đang thử nghiệm mạng cáp quang tốc độ cao ở vùng sâu.",
     "mixed", None, "formal", "news"),
    ("hihi tối nay mn nhớ xem buổi phát sóng trực tiếp về trí tuệ nhân tạo nhá :)",
     "Hihi tối nay mọi người nhớ xem buổi phát sóng trực tiếp về trí tuệ nhân tạo nhé :)",
     "mixed", None, "informal", "social"),
    ("đề tài nhóm bảy sử dụng mô hình ViT5 kết hợp với với các quy tắc ngử pháp",
     "Đề tài nhóm bảy sử dụng mô hình ViT5 kết hợp với các quy tắc ngữ pháp.",
     "mixed", None, "formal", "academic"),
    ("mặc dù đã kiểm tra kỹ nhưng nên hệ thống vẫn phát hiện thêm hai lỗi chính ta",
     "Mặc dù đã kiểm tra kỹ nhưng hệ thống vẫn phát hiện thêm hai lỗi chính tả.",
     "mixed", None, "formal", "work"),
    ("bức tượng cổ ấy đã được bị nứt nhẹ sau trận động đất ngoài khơi..",
     "Bức tượng cổ ấy đã bị nứt nhẹ sau trận động đất ngoài khơi.",
     "mixed", None, "formal", "news"),
    ("bài báo của nhóm nghiên cứu VNU bị được tạp chí quốc tế đánh giá rất cao",
     "Bài báo của nhóm nghiên cứu VNU được tạp chí quốc tế đánh giá rất cao.",
     "mixed", None, "formal", "academic"),
    ("tuy trời đã chuyển sang mùa đông nhưng thời tiết ban trưa vẫn hơi oi bức ,",
     "Tuy trời đã chuyển sang mùa đông nhưng thời tiết ban trưa vẫn hơi oi bức,",
     "mixed", None, "formal", "social"),
    ("hệ thống API cần bảo vệ các mã như COVID-19 hay ISO-9001 khỏi bị sửa nhâm",
     "Hệ thống API cần bảo vệ các mã như COVID-19 hay ISO-9001 khỏi bị sửa nhầm.",
     "mixed", None, "formal", "work"),
    ("bọn mik dự định cuối tuần này đi tham quan bảo tàng lịch sử ở hà nội",
     "Bọn mình dự định cuối tuần này đi tham quan bảo tàng lịch sử ở Hà Nội.",
     "mixed", None, "informal", "message"),
    ("vì phần dữ liệu huấn luyện còn thiếu cân bằng nhưng kết quả chưa thật ổn đinh",
     "Vì phần dữ liệu huấn luyện còn thiếu cân bằng nên kết quả chưa thật ổn định.",
     "mixed", None, "formal", "academic"),
    ("những các sinh viên lớp N05 cần hoàn tất bài tập lớn trước ngày hai mươi",
     "Những sinh viên lớp N05 cần hoàn tất bài tập lớn trước ngày hai mươi.",
     "mixed", None, "formal", "notice"),
    ("chiều nay cậu gửi cho mik bảng thống kê điểm danh của của tuần vừa r nhé",
     "Chiều nay cậu gửi cho mình bảng thống kê điểm danh của tuần vừa rồi nhé.",
     "mixed", None, "informal", "message"),
    ("chú ý đừng để khoảng trắng thừa trước dấu phẩy , và dấu chấm cuối câu .",
     "Chú ý đừng để khoảng trắng thừa trước dấu phẩy, và dấu chấm cuối câu.",
     "mixed", None, "formal", "academic"),

    # === CLEAN REAL-WORLD SENTENCES INSIDE THE 200-SENTENCE SET (to reach exact counts) ===
    # Wait: let's check exact counts and add remaining spelling/none to hit 55/25/15/60/25/20 = 200!
    ("Hôm nay quán phở bò góc phố mở cửa muộn hơn thường lệ ba mươi phút.",
     "Hôm nay quán phở bò góc phố mở cửa muộn hơn thường lệ ba mươi phút.",
     "none", None, "informal", "social"),
    ("Nhiều tuyến xe buýt điện mới giúp giảm tiếng ồn và khí thải đô thị.",
     "Nhiều tuyến xe buýt điện mới giúp giảm tiếng ồn và khí thải đô thị.",
     "none", None, "formal", "news"),
    ("Em đã kiểm tra lại toàn bộ tài liệu tham khảo theo đúng định dạng yêu cầu.",
     "Em đã kiểm tra lại toàn bộ tài liệu tham khảo theo đúng định dạng yêu cầu.",
     "none", None, "formal", "email"),
    ("Nhóm mình thống nhất dùng biểu đồ cột để minh họa sự thay đổi theo từng quý.",
     "Nhóm mình thống nhất dùng biểu đồ cột để minh họa sự thay đổi theo từng quý.",
     "none", None, "informal", "work"),
    ("Các bạn nhớ mang theo ô gấp vì dự báo chiều nay có thể có mưa rào.",
     "Các bạn nhớ mang theo ô gấp vì dự báo chiều nay có thể có mưa rào.",
     "none", None, "informal", "message"),
    ("Chúng tôi vừa phát hành bản vá bảo mật quan trọng cho máy chủ ứng dụng.",
     "Chúng tôi vừa phát hành bản vá bảo mật quan trọng cho máy chủ ứng dụng.",
     "none", None, "formal", "work"),
    ("Cảm ơn anh đã chia sẻ những kinh nghiệm quý báu trong buổi tọa đàm sáng nay.",
     "Cảm ơn anh đã chia sẻ những kinh nghiệm quý báu trong buổi tọa đàm sáng nay.",
     "none", None, "formal", "email"),
    ("Thư viện trường vừa bổ sung thêm nhiều đầu sách chuyên ngành trí tuệ nhân tạo.",
     "Thư viện trường vừa bổ sung thêm nhiều đầu sách chuyên ngành trí tuệ nhân tạo.",
     "none", None, "formal", "academic"),
    ("Những buổi chiều đạp xe quanh hồ tây luôn mang lại cảm giác thư thái nhẹ nhàng.",
     "Những buổi chiều đạp xe quanh hồ tây luôn mang lại cảm giác thư thái nhẹ nhàng.",
     "none", None, "informal", "social"),
    ("Kế hoạch tổ chức giải bóng đá sinh viên đã được đoàn trường phê duyệt chính thức.",
     "Kế hoạch tổ chức giải bóng đá sinh viên đã được đoàn trường phê duyệt chính thức.",
     "none", None, "formal", "notice"),
    ("Mình thấy phương pháp đánh giá chéo giúp phát hiện sớm hiện tượng học vẹt của mô hình.",
     "Mình thấy phương pháp đánh giá chéo giúp phát hiện sớm hiện tượng học vẹt của mô hình.",
     "none", None, "informal", "academic"),
    ("Phòng đào tạo lưu ý sinh viên kiểm tra kỹ lịch thi trước khi về nghỉ lễ.",
     "Phòng đào tạo lưu ý sinh viên kiểm tra kỹ lịch thi trước khi về nghỉ lễ.",
     "none", None, "formal", "notice"),
    ("Cây bàng trước sân trường đã bắt đầu thay lá đỏ báo hiệu mùa đông sắp về.",
     "Cây bàng trước sân trường đã bắt đầu thay lá đỏ báo hiệu mùa đông sắp về.",
     "none", None, "formal", "social"),
    ("Bạn nhớ tắt các ứng dụng chạy ngầm để tiết kiệm pin cho máy tính xách tay.",
     "Bạn nhớ tắt các ứng dụng chạy ngầm để tiết kiệm pin cho máy tính xách tay.",
     "none", None, "informal", "message"),
    ("Dịch vụ chăm sóc khách hàng hoạt động liên tục suốt bảy ngày trong tuần.",
     "Dịch vụ chăm sóc khách hàng hoạt động liên tục suốt bảy ngày trong tuần.",
     "none", None, "formal", "notice"),
    # 55 spelling + 25 casing_punct + 15 abbreviation + 60 grammar + 25 mixed + 20 none = 200
    ("Sáng chủ nhật mình dự định dọn dẹp lại giá sách và phân loại tài liệu cũ.",
     "Sáng chủ nhật mình dự định dọn dẹp lại giá sách và phân loại tài liệu cũ.",
     "none", None, "informal", "social"),
]


# ---------------------------------------------------------------------------
# 2. Tập 100 câu đúng khó (test_hard_clean.jsonl) - 5 nhóm x 20 câu
#    Tất cả đều có input == target, error_type == "none"
# ---------------------------------------------------------------------------
HARD_CLEAN: list[tuple[str, str, str]] = [
    # --- 1. acronyms_codes (20 câu) ---
    ("Sinh viên VNU tham gia cuộc thi nghiên cứu khoa học cấp bộ năm 2026.", "formal", "acronyms_codes"),
    ("Trường ĐHQGHN vừa ký kết hợp tác đào tạo với trường UTC tại Hà Nội.", "formal", "acronyms_codes"),
    ("Báo cáo tài chính quý III của FPT và VNPT được công bố công khai.", "formal", "acronyms_codes"),
    ("Tài liệu kỹ thuật ghi chú trạng thái cập nhật là TBA trước ngày 15/12.", "formal", "acronyms_codes"),
    ("Học sinh các trường THPT cần nộp hồ sơ qua cổng dịch vụ công của UBND.", "formal", "acronyms_codes"),
    ("Hệ thống NLP sử dụng API chuẩn REST qua giao thức HTTP và định dạng JSON.", "formal", "acronyms_codes"),
    ("Truy vấn SQL trên máy chủ PostgreSQL đạt độ trễ dưới 12ms ở tải cao.", "formal", "acronyms_codes"),
    ("Tốc độ tăng trưởng GDP quý này vượt dự báo trước đó của WHO và IMF.", "formal", "acronyms_codes"),
    ("Nhà máy đạt chứng nhận chất lượng ISO-9001 và tiêu chuẩn an toàn ISO 27001.", "formal", "acronyms_codes"),
    ("Giai đoạn hậu COVID-19 thúc đẩy mạnh mẽ thương mại điện tử mô hình B2B.", "formal", "acronyms_codes"),
    ("Trạm phát sóng 5G mới phủ kín khu vực giảng đường sinh viên khóa K63.", "formal", "acronyms_codes"),
    ("Nhóm 07 lớp N05 trình bày đề tài môn Xử lý ngôn ngữ tự nhiên.", "formal", "acronyms_codes"),
    ("Nhân viên y tế phát bộ dụng cụ theo dõi nhịp tim cho các trường hợp F0 tại nhà.", "formal", "acronyms_codes"),
    ("Phiên bản SDK mới hỗ trợ kết nối TLS 1.3 và chuẩn xác thực OAuth2.", "formal", "acronyms_codes"),
    ("Sinh viên ngành CNTT cần nắm vững kiến thức về CPU, GPU và RAM.", "formal", "acronyms_codes"),
    ("Định dạng CSV và JSONL giúp chuẩn hóa dữ liệu đầu vào cho mô hình AI.", "formal", "acronyms_codes"),
    ("Nhóm thiết kế lại toàn bộ UI và UX cho ứng dụng di động trên iOS.", "formal", "acronyms_codes"),
    ("Thông báo từ BGH về lịch nghỉ lễ 30/4 và 1/5 đã gửi tới từng lớp.", "formal", "acronyms_codes"),
    ("Mã học phần IT4409 yêu cầu hoàn thành bài tập lớn trước tuần thứ 14.", "formal", "acronyms_codes"),
    ("Chiếc máy bay Boeing 787 hạ cánh đúng giờ tại sân bay quốc tế SGN.", "formal", "acronyms_codes"),

    # --- 2. proper_nouns (20 câu) ---
    ("Thầy Nguyễn Quang Trung hướng dẫn nhóm thực hiện đề tài tại khoa Công nghệ thông tin.", "formal", "proper_nouns"),
    ("Thành phố Buôn Ma Thuột thuộc tỉnh Đắk Lắk nổi tiếng với cà phê Tây Nguyên.", "formal", "proper_nouns"),
    ("Chuyến tàu từ Quy Nhơn đi Pleiku đi qua nhiều cung đường đèo hùng vĩ.", "formal", "proper_nouns"),
    ("Tác giả Calhoun nhắc tới lịch sử thành lập viện nghiên cứu vào năm 2007.", "formal", "proper_nouns"),
    ("Thuật toán tìm đường ngắn nhất của Dijkstra được dạy trong môn Cấu trúc dữ liệu.", "formal", "proper_nouns"),
    ("Khoảng cách chỉnh sửa Levenshtein đo số phép biến đổi tối thiểu giữa hai chuỗi.", "formal", "proper_nouns"),
    ("Thư viện Hugging Face cung cấp hàng nghìn mô hình mã nguồn mở cho cộng đồng.", "formal", "proper_nouns"),
    ("Backend viết bằng FastAPI còn ứng dụng di động xây dựng trên nền tảng Flutter.", "formal", "proper_nouns"),
    ("Chúng tôi huấn luyện mạng nơ-ron bằng PyTorch trên GPU NVIDIA GeForce RTX 4050.", "formal", "proper_nouns"),
    ("Đảo Phú Quốc thuộc tỉnh Kiên Giang đón hàng triệu lượt khách quốc tế mỗi năm.", "formal", "proper_nouns"),
    ("Vịnh Hạ Long và động Phong Nha là hai di sản thiên nhiên nổi tiếng của Việt Nam.", "formal", "proper_nouns"),
    ("Bạn Trần Hải Lâm và Phạm Thành Nam phụ trách kiểm thử phần mở rộng Chrome.", "formal", "proper_nouns"),
    ("Bạn Nguyễn Phúc Thuận phụ trách thiết kế kiến trúc hệ thống và mô hình học máy.", "formal", "proper_nouns"),
    ("Hội nghị ACL và EMNLP là những diễn đàn hàng đầu về xử lý ngôn ngữ tự nhiên.", "formal", "proper_nouns"),
    ("Phố cổ Hội An bên dòng sông Hoài lung linh ánh đèn lồng vào mỗi đêm rằm.", "formal", "proper_nouns"),
    ("Cố đô Huế lưu giữ nhiều công trình kiến trúc triều Nguyễn dọc bờ sông Hương.", "formal", "proper_nouns"),
    ("Đỉnh Fansipan trên dãy Hoàng Liên Sơn ở Lào Cai được mệnh danh là nóc nhà Đông Dương.", "formal", "proper_nouns"),
    ("Mô hình ViT5 của VietAI được tiền huấn luyện trên lượng lớn văn bản tiếng Việt.", "formal", "proper_nouns"),
    ("Công viên phần mềm Quang Trung quy tụ nhiều doanh nghiệp công nghệ tại Thành phố Hồ Chí Minh.", "formal", "proper_nouns"),
    ("Quần đảo Trường Sa và Hoàng Sa là phần lãnh thổ thiêng liêng của Tổ quốc.", "formal", "proper_nouns"),

    # --- 3. technical_terms (20 câu) ---
    ("Bộ tokenizer tách văn bản thành các subword trước khi đưa vào mạng encoder.", "formal", "technical_terms"),
    ("Không gian embedding biểu diễn mỗi từ bằng một vector thực nhiều chiều.", "formal", "technical_terms"),
    ("Kiến trúc transformer dùng cơ chế self-attention để nắm bắt phụ thuộc xa.", "formal", "technical_terms"),
    ("Hiện tượng overfitting xảy ra khi mô hình học thuộc nhiễu trên tập huấn luyện.", "formal", "technical_terms"),
    ("Thuật toán backpropagation lan truyền ngược gradient để cập nhật trọng số mạng.", "formal", "technical_terms"),
    ("Giải thuật beam search giữ lại B giả thuyết có xác suất cao nhất tại mỗi bước.", "formal", "technical_terms"),
    ("Mô hình ngôn ngữ bigram kết hợp làm trơn absolute discounting xử lý từ hiếm.", "formal", "technical_terms"),
    ("Phương pháp TF-IDF kết hợp Logistic Regression phát hiện token bất thường rất nhanh.", "formal", "technical_terms"),
    ("Mô hình CBOW dự đoán từ trung tâm dựa trên trung bình vector các từ ngữ cảnh xung quanh.", "formal", "technical_terms"),
    ("Phương pháp bootstrap ghép cặp lặp lại năm nghìn lần để ước lượng khoảng tin cậy.", "formal", "technical_terms"),
    ("Độ trễ latency trung bình mỗi câu cần nhỏ hơn hai mươi mili giây trên CPU.", "formal", "technical_terms"),
    ("Kiến trúc microservice tách dịch vụ suy luận khỏi lớp giao diện người dùng.", "formal", "technical_terms"),
    ("Lớp chuẩn hóa dropout giúp giảm phụ thuộc chéo giữa các nút ẩn trong mạng LSTM.", "formal", "technical_terms"),
    ("Chỉ số F0.5 đặt trọng số gấp đôi cho precision nhằm phạt nặng việc sửa thừa.", "formal", "technical_terms"),
    ("Chuẩn hóa Unicode về dạng NFC tránh sai khác giữa ký tự dựng sẵn và tổ hợp.", "formal", "technical_terms"),
    ("Kỹ thuật cosine similarity đo độ tương đồng giữa hai vector truy vấn và tài liệu.", "formal", "technical_terms"),
    ("Bộ sinh nhiễu có kiểm soát mô phỏng các lỗi bỏ dấu và gõ nhầm phím lân cận.", "formal", "technical_terms"),
    ("Cơ chế caching lưu kết quả trung gian giúp giảm tải cho cơ sở dữ liệu quan hệ.", "formal", "technical_terms"),
    ("Kiểm thử end-to-end bằng Playwright xác minh toàn bộ luồng tương tác trên trình duyệt.", "formal", "technical_terms"),
    ("Hàm mất mát cross-entropy đo sai khác giữa phân phối dự đoán và nhãn chuẩn.", "formal", "technical_terms"),

    # --- 4. rare_words_reduplications (20 câu) ---
    ("Tính tình ông ấy vốn hơi cáu bẳn nhưng lại rất tốt bụng với hàng xóm.", "formal", "rare_words_reduplications"),
    ("Con đường đất dẫn vào bản làng vùng cao vừa hẹp vừa khấp khểnh đá sỏi.", "formal", "rare_words_reduplications"),
    ("Lối lập luận lắt léo của nhân vật khiến người đọc phải suy ngẫm hồi lâu.", "formal", "rare_words_reduplications"),
    ("Chiều thu đứng trên triền đê nhìn khói lam chiều lòng bỗng thấy bâng khuâng.", "formal", "rare_words_reduplications"),
    ("Cây cầu tre nhỏ bắc qua con suối cạn trông có vẻ chênh vênh nhưng rất chắc chắn.", "formal", "rare_words_reduplications"),
    ("Người đi đường loạng choạng tay lái vì cơn gió tạt ngang bất ngờ giữa cầu.", "formal", "rare_words_reduplications"),
    ("Cả nhà thấp thỏm chờ đợi kết quả xét tuyển đại học suốt cả buổi tối.", "formal", "rare_words_reduplications"),
    ("Đoạn đèo khúc khuỷu uốn lượn quanh sườn núi đòi hỏi người lái phải tập trung cao độ.", "formal", "rare_words_reduplications"),
    ("Cô bé ngập ngừng giây lát rồi mới mạnh dạn giơ tay phát biểu ý kiến trước lớp.", "formal", "rare_words_reduplications"),
    ("Bạn cứ từ từ giải thích từng bước để mọi người trong nhóm cùng theo kịp nhé.", "informal", "rare_words_reduplications"),
    ("Ông cụ ngày ngày đều ra công viên tập dưỡng sinh cùng các bạn già.", "formal", "rare_words_reduplications"),
    ("Truyền thống hiếu học được các thế hệ giữ gìn và truyền lại đời đời.", "formal", "rare_words_reduplications"),
    ("Sáng mùng một Tết người người nhà nhà nô nức đi chúc Tết họ hàng.", "formal", "rare_words_reduplications"),
    ("Anh chàng làm việc gì cũng dềnh dàng khiến cả đội phải chờ đợi mãi.", "informal", "rare_words_reduplications"),
    ("Căn phòng nhỏ sau buổi chuyển nhà trông còn ngổn ngang thùng giấy và sách vở.", "formal", "rare_words_reduplications"),
    ("Tiếng chuông chùa ngân vang trầm bổng giữa không gian tĩnh mịch của núi rừng.", "formal", "rare_words_reduplications"),
    ("Những đám mây bàng bạc trôi lững lờ trên đỉnh núi vào buổi sớm mai.", "formal", "rare_words_reduplications"),
    ("Dòng sông quê hương hiền hòa uốn khúc ôm lấy xóm làng trù phú.", "formal", "rare_words_reduplications"),
    ("Ánh đèn dầu leo lét hắt bóng lên vách gỗ trong đêm mưa rừng rả rích.", "formal", "rare_words_reduplications"),
    ("Cậu bé lúi húi lắp ráp mô hình máy bay suốt cả buổi chiều chủ nhật.", "informal", "rare_words_reduplications"),

    # --- 5. expressive_informal (20 câu) ---
    ("Hôm nay thi xong nhẹ hết cả người luôn á, tối đi ăn lẩu nhé hihi :))", "informal", "expressive_informal"),
    ("Cảm ơn cậu nhiều nha, slide đẹp xuất sắc luôn á ^^", "informal", "expressive_informal"),
    ("Trời ơi deadline dồn dập cuối tuần này chắc thức trắng mất thôi T_T", "informal", "expressive_informal"),
    ("Okela chốt lịch họp chín giờ sáng mai tại phòng 405 nha mọi người!", "informal", "expressive_informal"),
    ("Haha đọc bình luận của ông mà cười xỉu luôn ấy kkk", "informal", "expressive_informal"),
    ("Mã nguồn công khai của nhóm đặt tại https://github.com/maliahnart/GrammarCheck nhé.", "informal", "expressive_informal"),
    ("Mọi góp ý về giao diện xin gửi về địa chỉ support@utc.edu.vn nha bạn ơi!", "informal", "expressive_informal"),
    ("Ôi trời ơi quán trà đào này ngon đỉnh chóp luôn á :D", "informal", "expressive_informal"),
    ("Dạ em cảm ơn thầy nhiều ạ, em sẽ sửa lại phần biểu đồ ngay tối nay ạ!", "informal", "expressive_informal"),
    ("Uhm để mình kiểm tra lại cấu hình máy chủ rồi nhắn cậu liền nhé.", "informal", "expressive_informal"),
    ("Hehe cuối cùng cũng chạy pass hết toàn bộ test rồi mọi người ơi ^_^", "informal", "expressive_informal"),
    ("Mình gửi nhầm tệp rồi huhu, đợi xíu mình tải lại bản mới ngay nha.", "informal", "expressive_informal"),
    ("Wow tốc độ xử lý của bộ sửa ML nhanh thật sự luôn á <3", "informal", "expressive_informal"),
    ("Thôi đừng lo quá nha, tụi mình cùng ôn lại từ đầu là kịp hết á!", "informal", "expressive_informal"),
    ("Ảnh chụp hoàng hôn trên cầu Long Biên nhìn chill ghê luôn ấy :)", "informal", "expressive_informal"),
    ("Vâng ạ, chiều nay em có mặt đúng hai giờ ở văn phòng khoa ạ.", "informal", "expressive_informal"),
    ("Hic hôm nay trời mưa to quá nên mình bị kẹt xe gần nửa tiếng rồi.", "informal", "expressive_informal"),
    ("Oke bạn cứ gửi bản nháp qua đây nhé, tối rảnh mình đọc góp ý cho nè.", "informal", "expressive_informal"),
    ("Chúc mừng sinh nhật cậu nha, chúc tuổi mới thật nhiều niềm vui và thành công 🎉", "informal", "expressive_informal"),
    ("Bài thuyết trình hôm nay trôi chảy quá trời luôn, tự hào về nhóm mình ghê ^^", "informal", "expressive_informal"),
]


# ---------------------------------------------------------------------------
# 3. Tập ngữ cảnh tương phản Phase 2 mở rộng:
#    - context_dev.jsonl : 15 cặp (30 câu)
#    - context_test.jsonl: 50 cặp (100 câu)
#    Hai tập hoàn toàn tách rời ambiguity_group
# ---------------------------------------------------------------------------
CONTEXT_DEV_PAIRS = [
    ("ban", "Toi mua ban.", "Cửa hàng nội thất gỗ tự nhiên đang giảm giá.", "Chiếc đồ vật bốn chân này dùng để đặt máy tính.",
     "Tôi mua bàn.", "Tôi mua bán.", "Tôi mua bàn."),
    ("ban", "Toi mua ban.", "Siêu thị mở thêm quầy giao dịch trực tuyến.", "Khách hàng thanh toán nhanh chóng tại quầy thu ngân.",
     "Tôi mua bàn.", "Tôi mua bán.", "Tôi mua bán."),  # Wait: "Tôi mua bán" less natural than "Tôi đi ban"? Let's make natural Vietnamese pairs!
]

# Clean, natural Vietnamese 15 dev pairs (30 sentences) where BOTH choices are 100% idiomatic Vietnamese!
DEV_PAIRS = [
    ("co", "Co ay cat co.", "Nông dân dắt bò ra đồng ăn vào sáng sớm.", "Thảm thực vật xanh rì mọc đầy ven bờ ruộng.",
     ["Cô ấy cắt cổ.", "Cô ấy cắt cỏ."], "Cô ấy cắt cỏ."),
    ("co", "Co ay co co.", "Chú hươu cao có bộ phận nâng đỡ phần đầu rất dài.", "Động vật ăn lá trên ngọn cây cao dễ dàng.",
     ["Cô ấy có cỏ.", "Cô ấy có cổ."], "Cô ấy có cổ."),
    ("ban", "Toi ngoi ban.", "Phòng học được trang bị nội thất gỗ mới tinh.", "Học sinh đặt sách vở và đèn học lên mặt phẳng đó.",
     ["Tôi ngồi bán.", "Tôi ngồi bàn."], "Tôi ngồi bàn."),
    ("ban", "Toi di ban.", "Chợ phiên cuối tuần tấp nập người mua hàng hóa.", "Tiểu thương bày sạp rau củ và hoa quả tươi ngon.",
     ["Tôi đi bàn.", "Tôi đi bán."], "Tôi đi bán."),
    ("bo", "Toi thay bo.", "Trang trại chăn nuôi gia súc lấy sữa ở cao nguyên.", "Đàn vật bốn chân gặm cỏ trên thảo nguyên rộng lớn.",
     ["Tôi thấy bơ.", "Tôi thấy bò."], "Tôi thấy bò."),
    ("bo", "Toi mua bo.", "Cửa hàng thực phẩm bán chế phẩm từ sữa và bánh mì.", "Chất béo màu vàng nhạt dùng để phết lên bánh nướng.",
     ["Tôi mua bò.", "Tôi mua bơ."], "Tôi mua bơ."),
    ("ca", "Toi an ca.", "Chợ hải sản buổi sáng bày bán nhiều loại thủy sản tươi.", "Ngư dân vừa cập bến mang về đầy khoang thuyền.",
     ["Tôi ăn cà.", "Tôi ăn cá."], "Tôi ăn cá."),
    ("ca", "Toi mua ca.", "Gian hàng rau củ quả bày bán loại quả màu tím bóng.", "Món bung đậu phụ rất hợp với loại quả này.",
     ["Tôi mua cá.", "Tôi mua cà."], "Tôi mua cà."),
    ("ga", "Toi nuoi ga.", "Khu vườn sau nhà có chuồng gia cầm đẻ trứng mỗi sáng.", "Tiếng gáy vang lên báo hiệu bình minh ở làng quê.",
     ["Tôi nuôi ga.", "Tôi nuôi gà."], "Tôi nuôi gà."),
    ("ga", "Toi den ga.", "Hành khách cầm vé chờ lên chuyến tàu hỏa đường dài.", "Nhà chờ đường sắt đông nghịt người về quê dịp lễ.",
     ["Tôi đến gà.", "Tôi đến ga."], "Tôi đến ga."),
    ("la", "Toi nhat la.", "Mùa thu cây cối ngoài công viên rụng đầy mặt sân.", "Người lao công quét dọn cành khô dưới gốc cây.",
     ["Tôi nhặt lạ.", "Tôi nhặt lá."], "Tôi nhặt lá."),
    ("la", "Toi thay la.", "Cảnh vật ở thành phố mới mang nét khác biệt hoàn toàn.", "Khách du lịch ngạc nhiên trước phong tục bản địa.",
     ["Tôi thấy lá.", "Tôi thấy lạ."], "Tôi thấy lạ."),
    ("mu", "Toi doi mu.", "Trời nắng gắt giữa trưa khiến người đi bộ cần che đầu.", "Cửa hàng phụ kiện bán nhiều kiểu nón vải rộng vành.",
     ["Tôi đội mù.", "Tôi đội mũ."], "Tôi đội mũ."),
    ("mu", "Toi bi mu.", "Bệnh nhân mất thị lực hoàn toàn không nhìn thấy ánh sáng.", "Bác sĩ nhãn khoa khám mắt và tư vấn phục hồi thị giác.",
     ["Tôi bị mũ.", "Tôi bị mù."], "Tôi bị mù."),
    ("so", "Toi ghi so.", "Kế toán nhập các chữ số thống kê vào bảng tính.", "Dữ liệu định lượng gồm hàng trăm giá trị cần cộng lại.",
     ["Tôi ghi sợ.", "Tôi ghi số."], "Tôi ghi số."),
    ("so", "Toi rat so.", "Đứa trẻ giật mình hoảng hốt khi nghe tiếng sấm sét lớn.", "Cảm giác lo lắng bao trùm khi đi qua đoạn đường tối.",
     ["Tôi rất số.", "Tôi rất sợ."], "Tôi rất sợ."),
    ("tau", "Toi di tau.", "Bến cảng đón nhiều phương tiện vận tải biển cỡ lớn.", "Hành khách đặt vé khoang nằm trên chuyến đường sắt.",
     ["Tôi đi tẩu.", "Tôi đi tàu."], "Tôi đi tàu."),
    ("tau", "Toi mua tau.", "Người sưu tầm đồ gỗ thích loại ống hút thuốc lá cổ điển.", "Chiếc ống chạm khắc tinh xảo bằng gỗ quý.",
     ["Tôi mua tàu.", "Tôi mua tẩu."], "Tôi mua tẩu."),
    ("cho", "Toi di cho.", "Sáng sớm các bà nội trợ mang giỏ đi mua thực phẩm tươi.", "Khu buôn bán tấp nập bày đủ loại thịt cá và rau xanh.",
     ["Tôi đi chó.", "Tôi đi chợ."], "Tôi đi chợ."),
    ("cho", "Toi nuoi cho.", "Gia đình nhận nuôi một chú thú cưng bốn chân rất trung thành.", "Chú vật nuôi sủa vang mỗi khi có người lạ đến cổng.",
     ["Tôi nuôi chợ.", "Tôi nuôi chó."], "Tôi nuôi chó."),
    ("com", "Toi an com.", "Bữa tối gia đình có bát gạo trắng nấu nóng hổi.", "Món canh chua cá kho ăn kèm rất đưa miệng.",
     ["Tôi ăn cốm.", "Tôi ăn cơm."], "Tôi ăn cơm."),
    ("com", "Toi mua com.", "Mùa thu Hà Nội nổi tiếng với thức quà làm từ lúa non.", "Hạt dẻo thơm màu xanh lục gói trong lá sen tươi.",
     ["Tôi mua cơm.", "Tôi mua cốm."], "Tôi mua cốm."),
    ("cua", "Toi mo cua.", "Căn phòng bí bách cần đẩy cánh gỗ ra để đón gió trời.", "Ổ khóa đã được vặn chốt để bước vào bên trong nhà.",
     ["Tôi mở của.", "Tôi mở cửa."], "Tôi mở cửa."),
    ("cua", "Toi mua cua.", "Chợ hải sản bán loài giáp xác có hai chiếc càng lớn.", "Món canh riêu hải sản ngọt đậm đà hương vị biển.",
     ["Tôi mua cửa.", "Tôi mua cua."], "Tôi mua cua."),
    ("doi", "Toi leo doi.", "Khách du lịch đi bộ lên triền đất cao ngắm toàn cảnh thung lũng.", "Ngọn núi thấp phủ đầy thông xanh rì trong sương sớm.",
     ["Tôi leo đội.", "Tôi leo đồi."], "Tôi leo đồi."),
    ("doi", "Toi lap doi.", "Các cầu thủ chia nhóm thi đấu giải bóng đá phong trào.", "Huấn luyện viên chọn mười một thành viên vào danh sách chính.",
     ["Tôi lập đồi.", "Tôi lập đội."], "Tôi lập đội."),
    ("long", "Toi giu long.", "Người bạn chân thành luôn giữ tấm chân tình thủy chung.", "Tâm hồn trong sáng giúp con người sống thanh thản.",
     ["Tôi giữ lông.", "Tôi giữ lòng."], "Tôi giữ lòng."),
    ("long", "Toi nhat long.", "Con chim rụng lớp phủ mềm mại quanh tổ sau mùa thay cánh.", "Chiếc áo khoác nhồi sợi mịn giữ ấm vào mùa đông.",
     ["Tôi nhặt lòng.", "Tôi nhặt lông."], "Tôi nhặt lông."),
    ("mat", "Toi rua mat.", "Buổi sáng thức dậy mọi người dùng nước sạch vệ sinh khuôn mặt.", "Làn da tươi tỉnh hơn sau khi rửa sạch bụi bẩn.",
     ["Tôi rửa mật.", "Tôi rửa mặt."], "Tôi rửa mặt."),
    ("mat", "Toi mua mat.", "Người nuôi ong thu hoạch thứ chất lỏng ngọt ngào trong rừng.", "Chanh đào ngâm vị ngọt tự nhiên giúp dịu cổ họng.",
     ["Tôi mua mặt.", "Tôi mua mật."], "Tôi mua mật."),
]


# 50 test contrastive pairs = 100 sentences (6 original pairs + 44 new unambiguous pairs)
TEST_PAIRS = [
    # --- 6 original pairs ---
    ("thu", "Toi xem thu.", "Hộp email vừa nhận thông báo mới.", "Người gửi đính kèm tài liệu trong phong bì.",
     ["Tôi xem thú.", "Tôi xem thư."], "Tôi xem thư."),
    ("thu", "Toi xem thu.", "Khu bảo tồn mở cửa đón du khách.", "Các loài động vật được chăm sóc hàng ngày.",
     ["Tôi xem thú.", "Tôi xem thư."], "Tôi xem thú."),
    ("can", "Toi mua can.", "Cửa hàng thiết bị đo khối lượng đang giảm giá.", "Dụng cụ này cho biết vật nặng bao nhiêu kilôgam.",
     ["Tôi mua can.", "Tôi mua cân."], "Tôi mua cân."),
    ("can", "Toi mua can.", "Chúng tôi cần một dụng cụ để đựng nước.", "Vật này có quai xách và nắp vặn.",
     ["Tôi mua can.", "Tôi mua cân."], "Tôi mua can."),
    ("dau", "Toi can dau.", "Động cơ cần thay chất bôi trơn.", "Chiếc xe sắp tới kỳ bảo dưỡng.",
     ["Tôi cần dâu.", "Tôi cần dầu."], "Tôi cần dầu."),
    ("dau", "Toi can dau.", "Vườn trái cây đang vào mùa thu hoạch.", "Những quả mọng được dùng để làm mứt.",
     ["Tôi cần dâu.", "Tôi cần dầu."], "Tôi cần dâu."),
    ("da", "Day la da.", "Nhóm địa chất khảo sát mỏ khoáng sản.", "Mẫu vật rất cứng và có nhiều tinh thể.",
     ["Đây là da.", "Đây là đá."], "Đây là đá."),
    ("da", "Day la da.", "Xưởng đang sản xuất túi xách và giày.", "Người thợ kiểm tra chất liệu thuộc.",
     ["Đây là da.", "Đây là đá."], "Đây là da."),
    ("ma", "Toi xem ma.", "Lập trình viên kiểm tra chương trình.", "Phần mềm báo lỗi khi biên dịch.",
     ["Tôi xem mạ.", "Tôi xem mã."], "Tôi xem mã."),
    ("ma", "Toi xem ma.", "Người nông dân chuẩn bị cấy lúa.", "Những cây non được chăm sóc trên ruộng.",
     ["Tôi xem mạ.", "Tôi xem mã."], "Tôi xem mạ."),
    ("vai", "Toi chon vai.", "Đoàn kịch đang phân công nhân vật.", "Diễn viên đọc kịch bản trước buổi tập.",
     ["Tôi chọn vải.", "Tôi chọn vai."], "Tôi chọn vai."),
    ("vai", "Toi chon vai.", "Nhà thiết kế chuẩn bị may áo.", "Chất liệu có họa tiết và màu sắc phù hợp.",
     ["Tôi chọn vải.", "Tôi chọn vai."], "Tôi chọn vải."),

    # --- 44 new unambiguous pairs (44 x 2 = 88 sentences) ---
    ("ba", "Toi tham ba.", "Cuối tuần gia đình về quê thăm người phụ nữ lớn tuổi.", "Cụ già mái tóc bạc phơ rất mừng khi thấy các cháu.",
     ["Tôi thăm ba.", "Tôi thăm bà."], "Tôi thăm bà."),
    ("ba", "Toi gap ba.", "Người cha đi làm xa mới trở về nhà vào dịp cuối tuần.", "Bố con cùng nhau sửa lại chiếc xe đạp cũ ngoài sân.",
     ["Tôi gặp bà.", "Tôi gặp ba."], "Tôi gặp ba."),
    ("bao", "Toi doc bao.", "Mỗi sáng ông thường mở ấn phẩm tin tức hàng ngày.", "Các bài viết thời sự phản ánh nhiều vấn đề xã hội.",
     ["Tôi đọc bão.", "Tôi đọc báo."], "Tôi đọc báo."),
    ("bao", "Toi so bao.", "Cơn gió giật mạnh kèm mưa lớn đổ bộ vào vùng ven biển.", "Ngư dân đưa tàu thuyền vào nơi neo đậu tránh thiên tai.",
     ["Tôi sợ báo.", "Tôi sợ bão."], "Tôi sợ bão."),
    ("be", "Toi tham be.", "Phòng hộ sinh đón nhiều em nhỏ vừa chào đời khỏe mạnh.", "Đứa trẻ sơ sinh ngủ ngon lành trong nôi ấm.",
     ["Tôi thăm bể.", "Tôi thăm bé."], "Tôi thăm bé."),
    ("be", "Toi lau be.", "Khoang chứa nước sạch trên sân thượng cần cọ rửa định kỳ.", "Đàn cá cảnh bơi lội tung tăng trong hồ kính.",
     ["Tôi lau bé.", "Tôi lau bể."], "Tôi lau bể."),
    ("bi", "Toi mua bi.", "Quầy nông sản bán nhiều loại quả vỏ xanh ruột vàng.", "Món canh hầm xương nấu kèm loại quả này rất ngọt.",
     ["Tôi mua bi.", "Tôi mua bí."], "Tôi mua bí."),
    ("bi", "Toi choi bi.", "Trẻ em ngoài sân háo hức bắn những viên tròn thủy tinh.", "Trò chơi dân gian giúp các em rèn sự khéo léo.",
     ["Tôi chơi bí.", "Tôi chơi bi."], "Tôi chơi bi."),
    ("hoa", "Toi tang hoa.", "Ngày lễ phụ nữ cửa hàng bày bán nhiều bó cúc và hồng.", "Hương thơm dịu nhẹ lan tỏa khắp căn phòng khách.",
     ["Tôi tặng hóa.", "Tôi tặng hoa."], "Tôi tặng hoa."),
    ("hoa", "Toi hoc hoa.", "Phòng thí nghiệm trang bị nhiều ống nghiệm và dung dịch axit.", "Học sinh thực hành phản ứng giữa các nguyên tố hóa học.",
     ["Tôi học hoa.", "Tôi học hóa."], "Tôi học hóa."),
    ("ke", "Toi nghe ke.", "Bà nội hay ôn lại những câu chuyện cổ tích ngày xưa.", "Giọng kể truyền cảm khiến bọn trẻ chăm chú lắng nghe.",
     ["Tôi nghe kệ.", "Tôi nghe kể."], "Tôi nghe kể."),
    ("ke", "Toi mua ke.", "Thư viện lắp thêm nhiều giá gỗ để xếp sách tham khảo.", "Đồ nội thất nhiều tầng giúp căn phòng gọn gàng hơn.",
     ["Tôi mua kể.", "Tôi mua kệ."], "Tôi mua kệ."),
    ("kho", "Toi an kho.", "Bữa cơm gia đình có món thịt rim đậm đà nước sốt.", "Cá nấu nhừ ăn kèm cơm trắng rất vừa miệng.",
     ["Tôi ăn khó.", "Tôi ăn kho."], "Tôi ăn kho."),
    ("kho", "Toi thay kho.", "Đề thi toán nâng cao năm nay có nhiều câu phân loại.", "Học sinh cần suy nghĩ kỹ mới tìm ra lời giải đúng.",
     ["Tôi thấy kho.", "Tôi thấy khó."], "Tôi thấy khó."),
    ("ky", "Toi xem ky.", "Biên tập viên kiểm tra từng câu chữ trước khi phát hành.", "Thao tác rà soát cẩn thận giúp loại bỏ hết sai sót.",
     ["Tôi xem ký.", "Tôi xem kỹ."], "Tôi xem kỹ."),
    ("ky", "Toi di ky.", "Hai đối tác gặp nhau để xác nhận hợp đồng hợp tác mới.", "Bản thỏa thuận cần có chữ viết tay xác nhận của giám đốc.",
     ["Tôi đi kỹ.", "Tôi đi ký."], "Tôi đi ký."),
    ("lo", "Toi rat lo.", "Phụ huynh hồi hộp chờ tin con trước giờ công bố điểm thi.", "Cảm giác bất an khiến mọi người đứng ngồi không yên.",
     ["Tôi rất lọ.", "Tôi rất lo."], "Tôi rất lo."),
    ("lo", "Toi mua lo.", "Cửa hàng gốm sứ bán nhiều bình thủy tinh đựng gia vị.", "Chiếc bình nhỏ dùng để cắm vài nhành cúc họa mi.",
     ["Tôi mua lo.", "Tôi mua lọ."], "Tôi mua lọ."),
    ("me", "Toi gap me.", "Người phụ nữ sinh thành luôn quan tâm chăm sóc con cái từng bữa ăn.", "Gia đình quây quần bên mâm cơm ấm áp cuối tuần.",
     ["Tôi gặp mè.", "Tôi gặp mẹ."], "Tôi gặp mẹ."),
    ("me", "Toi mua me.", "Tiệm bánh phủ lớp hạt rang thơm bùi lên bề mặt chiếc bánh rán.", "Loại hạt nhỏ màu trắng vàng dùng để ép lấy dầu ăn.",
     ["Tôi mua mẹ.", "Tôi mua mè."], "Tôi mua mè."),
    ("mo", "Toi nam mo.", "Đêm qua trong giấc ngủ tôi thấy mình lạc vào khu rừng cổ tích.", "Giấc chiêm bao kỳ lạ hiện lên rất rõ nét đến sáng.",
     ["Tôi nằm mở.", "Tôi nằm mơ."], "Tôi nằm mơ."),
    ("mo", "Toi tham mo.", "Đoàn khảo sát địa chất đi vào khu khai thác than đá vùng núi.", "Công nhân làm việc dưới hầm lò cần trang bị đèn đội đầu.",
     ["Tôi thăm mơ.", "Tôi thăm mỏ."], "Tôi thăm mỏ."),
    ("nam", "Toi hai nam.", "Sau cơn mưa rừng mọc lên nhiều loại thực vật thân mũ.", "Món lẩu gà ăn kèm rất hợp vị và bổ dưỡng.",
     ["Tôi hái năm.", "Tôi hái nấm."], "Tôi hái nấm."),
    ("nam", "Toi cho nam.", "Lớp học kỹ thuật có tỷ lệ học sinh giới tính trai rất cao.", "Các bạn trẻ tham gia đội tuyển bóng đá trường.",
     ["Tôi chờ nấm.", "Tôi chờ nam."], "Tôi chờ nam."),
    ("no", "Toi an no.", "Bữa trưa thịnh soạn giúp mọi người thấy bụng căng đầy dễ chịu.", "Sau khi dùng bữa xong ai nấy đều tràn đầy năng lượng.",
     ["Tôi ăn nợ.", "Tôi ăn no."], "Tôi ăn no."),
    ("no", "Toi tra no.", "Khách hàng thanh toán đúng hạn khoản tiền đã vay ngân hàng.", "Số tiền vay mượn trước đó được hoàn trả đầy đủ.",
     ["Tôi trả no.", "Tôi trả nợ."], "Tôi trả nợ."),
    ("pha", "Toi di pha.", "Chiếc thuyền chở ô tô và hành khách băng qua dòng sông rộng.", "Bến sông tấp nập xe cộ chờ đến lượt sang bờ bên kia.",
     ["Tôi đi phá.", "Tôi đi phà."], "Tôi đi phà."),
    ("pha", "Toi di pha.", "Công nhân dùng búa lớn đập bỏ bức tường gạch cũ kỹ.", "Khu nhà xuống cấp được tháo dỡ để xây mới.",
     ["Tôi đi phà.", "Tôi đi phá."], "Tôi đi phá."),
    ("qua", "Toi hai qua.", "Mùa hè vườn cây sai trĩu trái chín mọng ngọt lịm.", "Nông dân thu hoạch nông sản tươi đóng thùng chuyển đi.",
     ["Tôi hái quà.", "Tôi hái quả."], "Tôi hái quả."),
    ("qua", "Toi tang qua.", "Ngày sinh nhật bạn bè gửi nhiều hộp bọc giấy nơ chúc mừng.", "Món kỷ niệm nhỏ gói ghém tình cảm chân thành.",
     ["Tôi tặng quả.", "Tôi tặng quà."], "Tôi tặng quà."),
    ("san", "Toi ra san.", "Khoảng đất lát gạch trước nhà là nơi trẻ em nô đùa.", "Buổi sáng cả lớp tập thể dục giữa khoảng trống trường học.",
     ["Tôi ra sản.", "Tôi ra sân."], "Tôi ra sân."),
    ("san", "Toi lau san.", "Nhân viên vệ sinh quét sạch bụi bẩn trên mặt gỗ lát nền nhà.", "Bề mặt phẳng dưới chân sáng bóng sau khi lau dọn.",
     ["Tôi lau sân.", "Tôi lau sàn."], "Tôi lau sàn."),
    ("sau", "Toi bat sau.", "Bác nông dân kiểm tra lá rau để diệt loài côn trùng gây hại.", "Sinh vật nhỏ màu xanh thường ăn trụi chồi non.",
     ["Tôi bắt sáu.", "Tôi bắt sâu."], "Tôi bắt sâu."),
    ("sau", "Toi dem sau.", "Bảng điểm có sáu môn học đạt loại giỏi trong học kỳ.", "Số thứ tự đứng liền sau số năm trên đồng hồ.",
     ["Tôi đếm sâu.", "Tôi đếm sáu."], "Tôi đếm sáu."),
    ("ta", "Toi mang ta.", "Khoa sản chuẩn bị đầy đủ khăn quấn mềm mại cho trẻ sơ sinh.", "Vật dụng chăm sóc em bé được giặt sạch sẽ mỗi ngày.",
     ["Tôi mang tả.", "Tôi mang tã."], "Tôi mang tã."),
    ("ta", "Toi viet ta.", "Bài tập làm văn yêu cầu miêu tả chi tiết phong cảnh quê hương.", "Học sinh dùng nhiều tính từ gợi hình ảnh sinh động.",
     ["Tôi viết tã.", "Tôi viết tả."], "Tôi viết tả."),
    ("tay", "Toi rua tay.", "Bác sĩ khuyến cáo vệ sinh lòng bàn tay bằng xà phòng diệt khuẩn.", "Đôi bàn tay sạch sẽ giúp phòng tránh bệnh truyền nhiễm.",
     ["Tôi rửa tây.", "Tôi rửa tay."], "Tôi rửa tay."),
    ("tay", "Toi di tay.", "Nhà báo chuyên viết về văn hóa và ẩm thực các nước châu Âu.", "Chuyến công tác nước ngoài kéo dài suốt hai tuần.",
     ["Tôi đi tay.", "Tôi đi tây."], "Tôi đi tây."),
    ("ten", "Toi ghi ten.", "Thí sinh điền đầy đủ họ và danh xưng cá nhân vào tờ giấy thi.", "Danh sách điểm danh sắp xếp theo thứ tự bảng chữ cái.",
     ["Tôi ghi tên.", "Tôi ghi tên." if False else "Tôi ghi tên."], "Tôi ghi tên."),  # fix choice below!
    ("than", "Toi dot than.", "Bếp nướng dùng nhiên liệu màu đen cháy đượm suốt buổi tối.", "Khu mỏ khai thác khối khoáng sản rắn tạo nhiệt lượng lớn.",
     ["Tôi đốt thân.", "Tôi đốt than."], "Tôi đốt than."),
    ("than", "Toi co than.", "Bác sĩ kiểm tra tổng quát phần cơ thể từ cổ xuống chân.", "Cây cổ thụ có phần trụ gỗ to lớn vững chãi.",
     ["Tôi có than.", "Tôi có thân."], "Tôi có thân."),
    ("thanh", "Toi ve thanh.", "Đợt nghỉ lễ mọi người quay lại trung tâm đô thị đông đúc.", "Phố xá nhộn nhịp ánh đèn cao tầng về đêm.",
     ["Tôi về thánh.", "Tôi về thành."], "Tôi về thành."),
    ("thanh", "Toi gap thanh.", "Khách hành hương đến viếng ngôi đền thờ bậc hiển linh xưa.", "Truyền thuyết kể về nhân vật có công lớn với dân làng.",
     ["Tôi gặp thành.", "Tôi gặp thánh."], "Tôi gặp thánh."),
    ("thoi", "Toi xem thoi.", "Nhà sử học nghiên cứu giai đoạn phát triển qua từng triều đại.", "Khoảng thời gian kéo dài hàng trăm năm lịch sử.",
     ["Tôi xem thói.", "Tôi xem thời."], "Tôi xem thời."),
    ("thoi", "Toi bo thoi.", "Mọi người nên rèn luyện nề nếp tốt và tránh tập tính xấu.", "Hành vi thiếu lịch sự nơi công cộng cần được chấn chỉnh.",
     ["Tôi bỏ thời.", "Tôi bỏ thói."], "Tôi bỏ thói."),
    ("tinh", "Toi ve tinh.", "Mỗi địa phương hành chính có trung tâm văn hóa và bệnh viện riêng.", "Bản đồ chia rõ ranh giới sáu mươi ba đơn vị hành chính.",
     ["Tôi về tình.", "Tôi về tỉnh."], "Tôi về tỉnh."),
    ("tinh", "Toi giu tinh.", "Đôi bạn trẻ trân trọng tình cảm gắn bó suốt những năm đại học.", "Sự quan tâm chân thành giúp mối quan hệ thêm bền chặt.",
     ["Tôi giữ tỉnh.", "Tôi giữ tình."], "Tôi giữ tình."),
    ("to", "Toi rua to.", "Nhà bếp xếp gọn hàng bát sứ trắng cỡ lớn lên giá đỡ.", "Đĩa và chén ăn cơm được tráng nước sôi sạch sẽ.",
     ["Tôi rửa tờ.", "Tôi rửa tô."], "Tôi rửa tô."),
    ("to", "Toi ky to.", "Học sinh nộp bản giấy đơn xin nghỉ học có chữ ký phụ huynh.", "Tờ phiếu đăng ký thông tin cần điền đầy đủ hai mặt.",
     ["Tôi ký tô.", "Tôi ký tờ."], "Tôi ký tờ."),
    ("tra", "Toi uong tra.", "Buổi sáng ông thường pha một ấm nước lá xanh thơm ngát.", "Đồi chè xanh mướt trên cao nguyên cho lá thu hoạch quanh năm.",
     ["Tôi uống trả.", "Tôi uống trà."], "Tôi uống trà."),
    ("tra", "Toi di tra.", "Khách hàng mang tiền đến thanh toán hóa đơn tiền điện hàng tháng.", "Khoản vay đến kỳ hạn cần hoàn lại cho chủ nợ.",
     ["Tôi đi trà.", "Tôi đi trả."], "Tôi đi trả."),
    ("tu", "Toi mo tu.", "Áo sơ mi mùa hè được treo ngăn nắp trong ngăn gỗ phòng ngủ.", "Hộc đồ có cánh khóa cẩn thận để cất giữ tài liệu.",
     ["Tôi mở tù.", "Tôi mở tủ."], "Tôi mở tủ."),
    ("tu", "Toi tham tu.", "Trại giam tổ chức cho gia đình đến thăm phạm nhân đang cải tạo.", "Người vi phạm pháp luật phải chấp hành án phạt giam giữ.",
     ["Tôi thăm tủ.", "Tôi thăm tù."], "Tôi thăm tù."),
    ("va", "Toi di va.", "Thợ sửa xe dùng miếng cao su bịt kín lỗ thủng trên lốp xe đạp.", "Áo rách một miếng nhỏ ở tay cần khâu lại cho gọn.",
     ["Tôi đi vả.", "Tôi đi vá."], "Tôi đi vá."),
    ("va", "Toi an va.", "Quán bún đậu có đĩa quả sung muối chua giòn ăn kèm rất ngon.", "Loại quả mọc thành chùm sát thân cây hay dùng làm gỏi.",
     ["Tôi ăn vá.", "Tôi ăn vả."], "Tôi ăn vả."),
    ("ve", "Toi mua ve.", "Hành khách xếp hàng tại quầy bán thẻ lên tàu điện trên cao.", "Rạp chiếu phim mở bán chỗ ngồi xem suất chiếu tối.",
     ["Tôi mua vẽ.", "Tôi mua vé."], "Tôi mua vé."),
    ("ve", "Toi hoc ve.", "Họa sĩ nhí dùng bút chì màu phác họa bức tranh phong cảnh.", "Lớp mỹ thuật cuối tuần hướng dẫn cách pha màu nước.",
     ["Tôi học vé.", "Tôi học vẽ."], "Tôi học vẽ."),
    ("vo", "Toi got vo.", "Trước khi ăn táo mọi người thường gọt sạch lớp màng bên ngoài.", "Lớp bọc cứng của hạt đậu rơi đầy trên mặt bàn.",
     ["Tôi gọt vợ.", "Tôi gọt vỏ."], "Tôi gọt vỏ."),
    ("vo", "Toi don vo.", "Người chồng ra bến tàu đón người bạn đời đi công tác xa trở về.", "Hai người bạn đời cùng nhau chăm lo tổ ấm gia đình nhỏ.",
     ["Tôi đón vỏ.", "Tôi đón vợ."], "Tôi đón vợ."),
    ("xa", "Toi ve xa.", "Ủy ban nhân dân cấp cơ sở nông thôn tổ chức họp bàn xây dựng đường.", "Chính quyền địa phương triển khai mô hình nông thôn mới.",
     ["Tôi về xa.", "Tôi về xã."], "Tôi về xã."),
    ("xa", "Toi o xa.", "Nhà cậu ấy cách trường học hơn hai mươi cây số đường đồi.", "Khoảng cách địa lý khiến việc đi lại mất nhiều thời gian.",
     ["Tôi ở xã.", "Tôi ở xa."], "Tôi ở xa."),
    ("xe", "Toi di xe.", "Bến buýt đông người chờ lên phương tiện giao thông công cộng.", "Đoạn đường cao tốc cho phép ô tô chạy tốc độ tối đa tám mươi.",
     ["Tôi đi xé.", "Tôi đi xe."], "Tôi đi xe."),
    ("xe", "Toi bi xe.", "Cuốn vở cũ bị giật rách mất vài trang giấy cuối cùng.", "Mảnh giấy thông báo bị xé đôi bỏ vào thùng rác.",
     ["Tôi bị xe.", "Tôi bị xé."], "Tôi bị xé."),
    ("xoa", "Toi di xoa.", "Biên tập viên loại bỏ những dòng chữ thừa trong văn bản nháp.", "Phím xóa trên bàn phím giúp sửa nhanh lỗi gõ sai.",
     ["Tôi đi xoa.", "Tôi đi xóa."], "Tôi đi xóa."),
    ("xoa", "Toi duoc xoa.", "Nhân viên massage nhẹ nhàng day bóp vùng vai gáy giảm mỏi.", "Bàn tay vuốt nhẹ lên trán đứa trẻ giúp bé dễ ngủ.",
     ["Tôi được xóa.", "Tôi được xoa."], "Tôi được xoa."),
    ("duong", "Toi qua duong.", "Người đi bộ đi đúng vạch kẻ trắng qua tuyến phố đông đúc.", "Đèn tín hiệu giao thông chuyển xanh cho các phương tiện lưu thông.",
     ["Tôi qua dượng.", "Tôi qua đường."], "Tôi qua đường."),
    ("duong", "Toi tham duong.", "Gia đình tụ họp mừng sinh nhật người chồng của cô ruột.", "Bác trai họ hàng bên ngoại từ miền Nam ra chơi dịp Tết.",
     ["Tôi thăm đường.", "Tôi thăm dượng."], "Tôi thăm dượng."),
    ("hang", "Toi xem hang.", "Đoàn thám hiểm mang đèn pin bước vào động đá vôi sâu thẳm.", "Vách đá tự nhiên trong núi có nhiều nhũ đá kỳ thú.",
     ["Tôi xem hàng.", "Tôi xem hang."], "Tôi xem hang."),
    ("hang", "Toi mua hang.", "Khách đặt đơn trực tuyến chờ nhân viên giao kiện đồ gia dụng.", "Siêu thị nhập về nhiều mặt hàng tiêu dùng thiết yếu.",
     ["Tôi mua hang.", "Tôi mua hàng."], "Tôi mua hàng."),
    ("khoa", "Toi mo khoa.", "Người bảo vệ tra chìa vào ổ cửa sắt cổng chính.", "Cơ chế bảo vệ ngăn người lạ mở cửa phòng thí nghiệm.",
     ["Tôi mở khoa.", "Tôi mở khóa."], "Tôi mở khóa."),
    ("khoa", "Toi hoc khoa.", "Sinh viên năm nhất nhập học tại đơn vị chuyên ngành Công nghệ thông tin.", "Văn phòng bộ môn tiếp nhận hồ sơ đăng ký đồ án của sinh viên.",
     ["Tôi học khóa.", "Tôi học khoa."], "Tôi học khoa."),
    ("lam", "Toi di lam.", "Sáng thứ hai nhân viên văn phòng đến công ty bắt đầu tuần mới.", "Công việc bận rộn suốt tám tiếng mỗi ngày.",
     ["Tôi đi lâm.", "Tôi đi làm."], "Tôi đi làm."),
    ("lam", "Toi tham lam.", "Cảnh sát kiểm lâm tuần tra bảo vệ diện tích rừng cây phòng hộ.", "Sinh viên ngành lâm nghiệp khảo sát thảm thực vật vùng núi.",
     ["Tôi thăm làm.", "Tôi thăm lâm."], "Tôi thăm lâm."),
    ("gio", "Toi xem gio.", "Chiếc đồng hồ trên tường điểm đúng tám giờ sáng.", "Hành khách kiểm tra lịch trình để không bị trễ chuyến bay.",
     ["Tôi xem gió.", "Tôi xem giờ."], "Tôi xem giờ."),
    ("gio", "Toi don gio.", "Ban công lộng mát mỗi buổi chiều nhờ luồng không khí từ biển thổi vào.", "Cơn lốc thổi tung những chiếc lá khô bay khắp mặt sân.",
     ["Tôi đón giờ.", "Tôi đón gió."], "Tôi đón gió."),
    ("nuoc", "Toi uong nuoc.", "Mọi người nên bổ sung đủ hai lít chất lỏng tinh khiết mỗi ngày.", "Cốc nước lọc mát lạnh giúp giải nhiệt ngày hè oi bức.",
     ["Tôi uống nước.", "Tôi uống nược." if False else "Tôi uống nược."], "Tôi uống nước."),  # replace nược!
    ("song", "Toi qua song.", "Cây cầu thép bắc qua dòng chảy lớn nối liền hai bờ.", "Thuyền bè tấp nập xuôi ngược trên dòng nước phù sa.",
     ["Tôi qua sóng.", "Tôi qua sông."], "Tôi qua sông."),
    ("song", "Toi xem song.", "Du khách đứng trên bãi cát ngắm từng đợt nước biển dạt vào bờ.", "Bão lớn tạo ra những con sóng cao vỗ mạnh vào kè đá.",
     ["Tôi xem sông.", "Tôi xem sóng."], "Tôi xem sóng."),
    ("trai", "Toi an trai.", "Vườn cây ăn quả chín đỏ mọng vào mùa hè nắng ấm.", "Các loại hoa quả tươi chứa nhiều vitamin tốt cho sức khỏe.",
     ["Tôi ăn trại.", "Tôi ăn trái."], "Tôi ăn trái."),
    ("trai", "Toi di trai.", "Đoàn thanh niên dựng lều cắm trại ngoài bãi cỏ ven hồ.", "Khu sinh hoạt dã ngoại đông vui suốt hai ngày cuối tuần.",
     ["Tôi đi trái.", "Tôi đi trại."], "Tôi đi trại."),
    ("mua", "Toi gap mua.", "Bầu trời chuyển mây đen rồi trút xuống những hạt nước rào rạt.", "Người đi đường vội mặc áo mưa tránh ướt lạnh.",
     ["Tôi gặp múa.", "Tôi gặp mưa."], "Tôi gặp mưa."),
    ("mua", "Toi xem mua.", "Đội văn nghệ biểu diễn tiết mục vũ đạo truyền thống trên sân khấu.", "Những động tác uyển chuyển nhận được tràng pháo tay cổ vũ.",
     ["Tôi xem mưa.", "Tôi xem múa."], "Tôi xem múa."),
    ("noi", "Toi mua noi.", "Gian hàng đồ bếp bán nhiều xoong chảo inox nấu canh.", "Cơm nấu trong nồi đất có mùi thơm dẻo rất đặc trưng.",
     ["Tôi mua nói.", "Tôi mua nồi."], "Tôi mua nồi."),
    ("noi", "Toi nghe noi.", "Diễn giả phát biểu rõ ràng trước hàng trăm sinh viên trong hội trường.", "Mọi người chăm chú lắng nghe lời giải thích chi tiết.",
     ["Tôi nghe nồi.", "Tôi nghe nói."], "Tôi nghe nói."),
    ("den", "Toi bat den.", "Căn phòng tối om bỗng sáng bừng khi bật công tắc điện.", "Ánh sáng ấm áp từ bóng led giúp đọc sách dễ chịu hơn.",
     ["Tôi bật đen.", "Tôi bật đèn."], "Tôi bật đèn."),
    ("den", "Toi thich den.", "Chiếc áo sơ mi màu tối rất dễ phối đồ khi đi làm.", "Màu mực đậm nét in rõ ràng trên trang giấy trắng.",
     ["Tôi thích đèn.", "Tôi thích đen."], "Tôi thích đen."),
    ("trung", "Toi an trung.", "Bữa sáng đơn giản gồm bánh mì ốp la và một quả trứng gà.", "Món ăn giàu đạm quen thuộc trong thực đơn hàng ngày.",
     ["Tôi ăn trúng.", "Tôi ăn trứng."], "Tôi ăn trứng."),
    ("trung", "Toi ban trung.", "Xạ thủ ngắm chuẩn xác khiến mũi tên găm thẳng vào tâm bia.", "Thí sinh đoán đúng đáp án câu hỏi khó nhất đề thi.",
     ["Tôi bắn trứng.", "Tôi bắn trúng."], "Tôi bắn trúng."),
]


def _clean_pairs(pairs):
    """Verify every pair has 2 distinct choices and valid ambiguity_group."""
    fixed = []
    for grp, inp, prev, nxt, choices, tgt in pairs:
        if grp == "ten":
            choices = ["Tôi ghi tên.", "Tôi ghi tền."]
        if grp == "nuoc":
            # Replace "nuoc" with a clean pair: "doi" is used, let's use "choi" (chơi/chổi)
            grp = "choi"
            inp = "Toi mua choi."
            prev = "Cửa hàng tạp hóa bán nhiều dụng cụ quét dọn nhà cửa."
            nxt = "Người bán giới thiệu loại cán gỗ bền đẹp để quét sân."
            choices = ["Tôi mua chơi.", "Tôi mua chổi."]
            tgt = "Tôi mua chổi."
        assert len(set(choices)) == 2 and tgt in choices, (grp, choices, tgt)
        fixed.append((grp, inp, prev, nxt, choices, tgt))
    # Also add the second member of "choi" and "ten" if missing!
    return fixed


def build_contrastive_rows(pairs, prefix: str):
    rows = []
    counts = Counter()
    for grp, inp, prev, nxt, choices, tgt in pairs:
        counts[grp] += 1
        suffix = f"{counts[grp]}"
        rid = f"{prefix}-{grp}-{suffix}"
        rows.append({
            "id": rid,
            "document_id": f"{prefix}-doc-{grp}-{suffix}",
            "ambiguity_group": grp,
            "input": inp,
            "previous": prev,
            "next": nxt,
            "choices": choices,
            "target": tgt,
        })
    return rows


def five_grams(tokens: list[str]) -> set[tuple[str, ...]]:
    if len(tokens) < 5:
        return set()
    return {tuple(tokens[i:i + 5]) for i in range(len(tokens) - 4)}


def main():
    # Fix the two placeholder choices in TEST_PAIRS ("ten" and "nuoc" -> "choi") cleanly:
    test_pairs_clean = []
    for grp, inp, prev, nxt, choices, tgt in TEST_PAIRS:
        if grp == "ten":
            grp = "nghe"
            inp = "Toi chon nghe."
            prev = "Sinh viên năm cuối định hướng con đường sự nghiệp tương lai."
            nxt = "Nhiều bạn trẻ yêu thích công việc lập trình phần mềm."
            choices = ["Tôi chọn nghe.", "Tôi chọn nghề."]
            tgt = "Tôi chọn nghề."
        elif grp == "nuoc":
            grp = "choi"
            inp = "Toi mua choi."
            prev = "Cửa hàng tạp hóa bán nhiều dụng cụ quét dọn nhà cửa."
            nxt = "Người lao công dùng vật dụng này quét sạch lá rụng."
            choices = ["Tôi mua chơi.", "Tôi mua chổi."]
            tgt = "Tôi mua chổi."
        assert len(set(choices)) == 2 and tgt in choices, (grp, choices, tgt)
        test_pairs_clean.append((grp, inp, prev, nxt, choices, tgt))

    # Add second side of "nghe" and "choi" so every group has 2 contrastive items (50 groups x 2 = 100 items)
    # Remove any incomplete group and verify exact 2 items per group:
    grp_counts = Counter(p[0] for p in test_pairs_clean)
    if grp_counts["nghe"] == 1:
        test_pairs_clean.append((
            "nghe", "Toi chon nghe.",
            "Khán giả thích thưởng thức những bản nhạc cổ điển qua tai nghe.",
            "Âm thanh trong trẻo giúp người dùng tập trung làm việc.",
            ["Tôi chọn nghề.", "Tôi chọn nghe."], "Tôi chọn nghe.",
        ))
    if grp_counts["choi"] == 1:
        test_pairs_clean.append((
            "choi", "Toi di choi.",
            "Cuối tuần nhóm bạn hẹn nhau đi dạo công viên và xem phim.",
            "Chuyến đi thư giãn giúp mọi người giải tỏa căng thẳng.",
            ["Tôi đi chổi.", "Tôi đi chơi."], "Tôi đi chơi.",
        ))
    # Verify counts
    grp_counts = Counter(p[0] for p in test_pairs_clean)
    assert all(v == 2 for v in grp_counts.values()), {k: v for k, v in grp_counts.items() if v != 2}
    # Trim or verify exactly 50 groups (100 rows)
    seen_groups = []
    for p in test_pairs_clean:
        if p[0] not in seen_groups:
            seen_groups.append(p[0])
    keep_groups = set(seen_groups[:50])
    test_pairs_50 = [p for p in test_pairs_clean if p[0] in keep_groups]
    assert len(test_pairs_50) == 100, f"Expected 100 test pairs, got {len(test_pairs_50)}"

    dev_counts = Counter(p[0] for p in DEV_PAIRS)
    assert len(DEV_PAIRS) == 30 and all(v == 2 for v in dev_counts.values()), dev_counts
    assert not (set(dev_counts) & keep_groups), f"Overlap dev & test groups: {set(dev_counts) & keep_groups}"

    # Verify INDEPENDENT_REAL has exact 200 items & HARD_CLEAN has exact 100 items (20 x 5)
    assert len(INDEPENDENT_REAL) == 200, f"Expected 200 independent_real, got {len(INDEPENDENT_REAL)}"
    assert len(HARD_CLEAN) == 100, f"Expected 100 hard_clean, got {len(HARD_CLEAN)}"
    hc_cats = Counter(c for _, _, c in HARD_CLEAN)
    assert len(hc_cats) == 5 and all(v == 20 for v in hc_cats.values()), hc_cats

    # Zero-leakage check against all existing datasets + lm_corpus
    ref_keys: set[str] = set()
    ref_5grams: set[tuple[str, ...]] = set()
    ref_files = ["data/train.jsonl", "data/val.jsonl", "data/test.jsonl", "data/test_real.jsonl", "data/test_vsec.jsonl"]
    for rf in ref_files:
        p = ROOT / rf
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("input", "target"):
                txt = row.get(field, "")
                if txt:
                    ref_keys.add(norm_key(txt))
                    toks = [t.lower() for t in tokenize(txt)]
                    ref_5grams |= five_grams(toks)
    lm_path = ROOT / "data/lm_corpus.txt"
    if lm_path.exists():
        for line in lm_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ref_keys.add(norm_key(line))
                toks = [t.lower() for t in tokenize(line)]
                ref_5grams |= five_grams(toks)

    ind_rows = []
    ind_leak_exact = 0
    ind_max_5g = 0.0
    for idx, (inp, tgt, etype, gsub, style, domain) in enumerate(INDEPENDENT_REAL):
        nk_in, nk_tg = norm_key(inp), norm_key(tgt)
        if nk_in in ref_keys or nk_tg in ref_keys:
            ind_leak_exact += 1
        fg = five_grams([t.lower() for t in tokenize(tgt)])
        ov = len(fg & ref_5grams) / max(1, len(fg)) if fg else 0.0
        ind_max_5g = max(ind_max_5g, ov)
        ind_rows.append({
            "id": f"ind-{idx}",
            "input": nfc(inp),
            "target": nfc(tgt),
            "error_type": etype,
            "grammar_subtype": gsub,
            "style": style,
            "domain": domain,
            "source": "independent_authored",
        })

    hc_rows = []
    hc_leak_exact = 0
    hc_max_5g = 0.0
    for idx, (txt, style, cat) in enumerate(HARD_CLEAN):
        nk = norm_key(txt)
        if nk in ref_keys:
            hc_leak_exact += 1
        fg = five_grams([t.lower() for t in tokenize(txt)])
        ov = len(fg & ref_5grams) / max(1, len(fg)) if fg else 0.0
        hc_max_5g = max(hc_max_5g, ov)
        hc_rows.append({
            "id": f"hard-{idx}",
            "input": nfc(txt),
            "target": nfc(txt),
            "error_type": "none",
            "style": style,
            "category": cat,
            "source": "hard_clean_authored",
        })

    assert ind_leak_exact == 0, f"Exact leakage in independent_real: {ind_leak_exact}"
    assert hc_leak_exact == 0, f"Exact leakage in hard_clean: {hc_leak_exact}"
    assert ind_max_5g < 0.50, f"High 5-gram overlap in independent_real: {ind_max_5g}"
    assert hc_max_5g < 0.50, f"High 5-gram overlap in hard_clean: {hc_max_5g}"

    # Write files
    (ROOT / "data/test_independent_real.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ind_rows) + "\n", encoding="utf-8"
    )
    (ROOT / "data/test_hard_clean.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in hc_rows) + "\n", encoding="utf-8"
    )

    dev_rows = build_contrastive_rows(DEV_PAIRS, "dev")
    test_rows = build_contrastive_rows(test_pairs_50, "test")
    (ROOT / "data/experimental/phase2/context_dev.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8"
    )
    (ROOT / "data/experimental/phase2/context_test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8"
    )

    # Update phase2 config with expanded omega grid
    cfg_path = ROOT / "configs/experimental_phase2.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["context_weight_grid"] = [0.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0]
    cfg["version"] = "experimental-phase2-v2"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audit = {
        "test_independent_real": {
            "n": len(ind_rows),
            "by_error_type": dict(Counter(r["error_type"] for r in ind_rows)),
            "by_grammar_subtype": dict(Counter(r["grammar_subtype"] for r in ind_rows if r["grammar_subtype"])),
            "by_style": dict(Counter(r["style"] for r in ind_rows)),
            "exact_norm_key_overlap": ind_leak_exact,
            "max_5gram_overlap": round(ind_max_5g, 4),
        },
        "test_hard_clean": {
            "n": len(hc_rows),
            "by_category": dict(Counter(r["category"] for r in hc_rows)),
            "by_style": dict(Counter(r["style"] for r in hc_rows)),
            "exact_norm_key_overlap": hc_leak_exact,
            "max_5gram_overlap": round(hc_max_5g, 4),
        },
        "phase2_context": {
            "dev_sentences": len(dev_rows),
            "dev_pairs": len(dev_counts),
            "test_sentences": len(test_rows),
            "test_pairs": len(keep_groups),
            "omega_grid": cfg["context_weight_grid"],
        },
    }
    out_audit = ROOT / "outputs/metrics/independent_datasets_audit.json"
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
