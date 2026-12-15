"""Cập nhật cặp tương phản Phase 2 (đồng nhất input và choices trong mỗi cặp)."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vn_text import eval_form  # noqa: E402

# 15 dev pairs (30 rows): mỗi cặp 100% cùng input & cùng 2 choices, khác ngữ cảnh & đáp án.
DEV_SPECS = [
    ("co", "Toi nhin co.", ["Tôi nhìn cổ.", "Tôi nhìn cỏ."],
     ("Bác sĩ kiểm tra vùng họng và đốt sống phía sau gáy.", "Bệnh nhân bị sưng hạch ở phần nối đầu với vai.", "Tôi nhìn cổ."),
     ("Nông dân dắt đàn bò ra đồng xanh mướt vào sáng sớm.", "Thảm thực vật xanh rì mọc đầy ven bờ ruộng.", "Tôi nhìn cỏ.")),
    ("ban", "Toi tim ban.", ["Tôi tìm bàn.", "Tôi tìm bán."],
     ("Phòng học cần thêm nội thất gỗ đặt máy tính.", "Đồ vật bốn chân kê gọn gàng cạnh cửa sổ.", "Tôi tìm bàn."),
     ("Chợ phiên cuối tuần tấp nập tiểu thương bày sạp hàng hóa.", "Người kinh doanh giới thiệu sản phẩm cho khách hàng.", "Tôi tìm bán.")),
    ("bo", "Toi thay bo.", ["Tôi thấy bơ.", "Tôi thấy bò."],
     ("Tủ lạnh đựng chế phẩm từ sữa và ổ bánh mì nóng.", "Chất béo màu vàng nhạt dùng để phết lên bánh nướng.", "Tôi thấy bơ."),
     ("Trang trại chăn nuôi gia súc lấy sữa trên thảo nguyên rộng.", "Đàn vật bốn chân gặm cỏ ngoài đồng xanh.", "Tôi thấy bò.")),
    ("ca", "Toi chon ca.", ["Tôi chọn cà.", "Tôi chọn cá."],
     ("Gian hàng rau củ quả bày bán loại quả màu tím bóng.", "Món bung đậu phụ rất hợp với loại quả nấu chín mềm.", "Tôi chọn cà."),
     ("Chợ hải sản buổi sáng bày bán nhiều loại thủy sản tươi.", "Ngư dân vừa cập bến mang về đầy khoang thuyền.", "Tôi chọn cá.")),
    ("ga", "Toi den ga.", ["Tôi đến gà.", "Tôi đến ga."],
     ("Trang trại gia cầm nuôi hàng trăm con đẻ trứng mỗi sáng.", "Khu chuồng trại rộng rãi nằm phía sau khu vườn.", "Tôi đến gà."),
     ("Hành khách cầm vé chờ lên chuyến tàu hỏa đường dài.", "Nhà chờ đường sắt đông nghịt người về quê dịp lễ.", "Tôi đến ga.")),
    ("la", "Toi thay la.", ["Tôi thấy lá.", "Tôi thấy lạ."],
     ("Mùa thu cây cối ngoài công viên rụng đầy mặt sân.", "Tán cây xanh mướt đung đưa trong làn gió nhẹ.", "Tôi thấy lá."),
     ("Cảnh vật ở thành phố mới mang nét khác biệt hoàn toàn.", "Khách du lịch ngạc nhiên trước phong tục bản địa.", "Tôi thấy lạ.")),
    ("mu", "Toi noi ve mu.", ["Tôi nói về mũ.", "Tôi nói về mù."],
     ("Trời nắng gắt giữa trưa khiến người đi bộ cần che đầu.", "Cửa hàng phụ kiện bán nhiều kiểu nón vải rộng vành.", "Tôi nói về mũ."),
     ("Bệnh nhân mất thị lực hoàn toàn không nhìn thấy ánh sáng.", "Bác sĩ nhãn khoa tư vấn phục hồi thị giác.", "Tôi nói về mù.")),
    ("so", "Toi nghi den so.", ["Tôi nghĩ đến số.", "Tôi nghĩ đến sợ."],
     ("Kế toán nhập các chữ số thống kê vào bảng tính.", "Dữ liệu định lượng gồm hàng trăm giá trị cần cộng lại.", "Tôi nghĩ đến số."),
     ("Đứa trẻ giật mình hoảng hốt khi nghe tiếng sấm sét lớn.", "Cảm giác lo lắng bao trùm khi đi qua đoạn đường tối.", "Tôi nghĩ đến sợ.")),
    ("tau", "Toi xem tau.", ["Tôi xem tẩu.", "Tôi xem tàu."],
     ("Người sưu tầm đồ gỗ thích loại ống hút thuốc lá cổ điển.", "Chiếc ống chạm khắc tinh xảo bằng gỗ quý.", "Tôi xem tẩu."),
     ("Bến cảng đón nhiều phương tiện vận tải biển cỡ lớn.", "Hành khách đặt vé khoang nằm trên chuyến đường sắt.", "Tôi xem tàu.")),
    ("cho", "Toi tim cho.", ["Tôi tìm chợ.", "Tôi tìm chó."],
     ("Sáng sớm các bà nội trợ mang giỏ đi mua thực phẩm tươi.", "Khu buôn bán tấp nập bày đủ loại thịt cá và rau xanh.", "Tôi tìm chợ."),
     ("Gia đình bị lạc chú thú cưng bốn chân rất trung thành.", "Chú vật nuôi sủa vang mỗi khi có người lạ đến cổng.", "Tôi tìm chó.")),
    ("com", "Toi mua com.", ["Tôi mua cơm.", "Tôi mua cốm."],
     ("Bữa trưa văn phòng gọi suất gạo trắng nấu nóng hổi kèm thịt kho.", "Hộp đồ ăn trưa có canh chua và cá rán.", "Tôi mua cơm."),
     ("Mùa thu Hà Nội nổi tiếng với thức quà làm từ lúa non.", "Hạt dẻo thơm màu xanh lục gói trong lá sen tươi.", "Tôi mua cốm.")),
    ("cua", "Toi hoi ve cua.", ["Tôi hỏi về cửa.", "Tôi hỏi về cua."],
     ("Thợ mộc lắp đặt khung gỗ ra vào cho căn phòng mới.", "Ổ khóa đã được vặn chốt để bước vào bên trong nhà.", "Tôi hỏi về cửa."),
     ("Chợ hải sản bán loài giáp xác có hai chiếc càng lớn.", "Món canh riêu hải sản ngọt đậm đà hương vị biển.", "Tôi hỏi về cua.")),
    ("doi", "Toi nhin doi.", ["Tôi nhìn đội.", "Tôi nhìn đồi."],
     ("Các cầu thủ tập hợp chuẩn bị thi đấu giải bóng đá phong trào.", "Huấn luyện viên sắp xếp đội hình mười một thành viên.", "Tôi nhìn đội."),
     ("Khách du lịch ngắm triền đất cao phủ đầy thông xanh rì.", "Ngọn núi thấp ẩn hiện trong màn sương sớm.", "Tôi nhìn đồi.")),
    ("long", "Toi xem long.", ["Tôi xem lòng.", "Tôi xem lông."],
     ("Quán cháo sáng bày món nội tạng lợn luộc giòn ngon.", "Đĩa đồ ăn nóng hổi rắc hành hoa và hạt tiêu.", "Tôi xem lòng."),
     ("Con chim thay lớp phủ mềm mại quanh tổ sau mùa rét.", "Chiếc áo khoác nhồi sợi mịn giữ ấm vào mùa đông.", "Tôi xem lông.")),
    ("mat", "Toi mua mat.", ["Tôi mua mặt.", "Tôi mua mật."],
     ("Cửa hàng mỹ phẩm bán nhiều sản phẩm dưỡng da khuôn mặt.", "Khẩu trang y tế giúp che chắn bụi bẩn khi ra đường.", "Tôi mua mặt."),
     ("Người nuôi ong thu hoạch thứ chất lỏng ngọt ngào trong rừng.", "Chanh đào ngâm vị ngọt tự nhiên giúp dịu cổ họng.", "Tôi mua mật.")),
]

# 50 test pairs (100 rows): 6 cặp gốc + 44 cặp mới hoàn toàn đồng nhất input & choices.
TEST_SPECS = [
    # 6 cặp gốc giữ nguyên
    ("thu", "Toi xem thu.", ["Tôi xem thú.", "Tôi xem thư."],
     ("Hộp email vừa nhận thông báo mới.", "Người gửi đính kèm tài liệu trong phong bì.", "Tôi xem thư."),
     ("Khu bảo tồn mở cửa đón du khách.", "Các loài động vật được chăm sóc hàng ngày.", "Tôi xem thú.")),
    ("can", "Toi mua can.", ["Tôi mua can.", "Tôi mua cân."],
     ("Cửa hàng thiết bị đo khối lượng đang giảm giá.", "Dụng cụ này cho biết vật nặng bao nhiêu kilôgam.", "Tôi mua cân."),
     ("Chúng tôi cần một dụng cụ để đựng nước.", "Vật này có quai xách và nắp vặn.", "Tôi mua can.")),
    ("dau", "Toi can dau.", ["Tôi cần dâu.", "Tôi cần dầu."],
     ("Động cơ cần thay chất bôi trơn.", "Chiếc xe sắp tới kỳ bảo dưỡng.", "Tôi cần dầu."),
     ("Vườn trái cây đang vào mùa thu hoạch.", "Những quả mọng được dùng để làm mứt.", "Tôi cần dâu.")),
    ("da", "Day la da.", ["Đây là da.", "Đây là đá."],
     ("Nhóm địa chất khảo sát mỏ khoáng sản.", "Mẫu vật rất cứng và có nhiều tinh thể.", "Đây là đá."),
     ("Xưởng đang sản xuất túi xách và giày.", "Người thợ kiểm tra chất liệu thuộc.", "Đây là da.")),
    ("ma", "Toi xem ma.", ["Tôi xem mạ.", "Tôi xem mã."],
     ("Lập trình viên kiểm tra chương trình.", "Phần mềm báo lỗi khi biên dịch.", "Tôi xem mã."),
     ("Người nông dân chuẩn bị cấy lúa.", "Những cây non được chăm sóc trên ruộng.", "Tôi xem mạ.")),
    ("vai", "Toi chon vai.", ["Tôi chọn vải.", "Tôi chọn vai."],
     ("Đoàn kịch đang phân công nhân vật.", "Diễn viên đọc kịch bản trước buổi tập.", "Tôi chọn vai."),
     ("Nhà thiết kế chuẩn bị may áo.", "Chất liệu có họa tiết và màu sắc phù hợp.", "Tôi chọn vải.")),

    # 44 cặp mới (đều cùng input và cùng choices trong từng cặp, hoàn toàn tách biệt dev)
    ("ba", "Toi gap ba.", ["Tôi gặp ba.", "Tôi gặp bà."],
     ("Người cha đi làm xa mới trở về nhà vào dịp cuối tuần.", "Bố con cùng nhau sửa lại chiếc xe đạp cũ.", "Tôi gặp ba."),
     ("Cuối tuần gia đình về quê thăm người phụ nữ lớn tuổi.", "Cụ già mái tóc bạc phơ rất mừng khi thấy các cháu.", "Tôi gặp bà.")),
    ("bao", "Toi nghe bao.", ["Tôi nghe bão.", "Tôi nghe báo."],
     ("Cơn gió giật mạnh kèm mưa lớn đổ bộ vào vùng ven biển.", "Ngư dân đưa tàu thuyền vào nơi neo đậu tránh thiên tai.", "Tôi nghe bão."),
     ("Đài phát thanh điểm qua các ấn phẩm tin tức thời sự buổi sáng.", "Phóng viên đọc bài viết phản ánh nhiều vấn đề xã hội.", "Tôi nghe báo.")),
    ("be", "Toi nhin be.", ["Tôi nhìn bể.", "Tôi nhìn bé."],
     ("Khoang chứa nước sạch trên sân thượng có đàn cá cảnh bơi lội.", "Hồ kính trong suốt đặt ngay góc phòng khách.", "Tôi nhìn bể."),
     ("Phòng hộ sinh đón nhiều em nhỏ vừa chào đời khỏe mạnh.", "Đứa trẻ sơ sinh ngủ ngon lành trong nôi ấm.", "Tôi nhìn bé.")),
    ("bi", "Toi cam bi.", ["Tôi cầm bi.", "Tôi cầm bí."],
     ("Trẻ em ngoài sân háo hức bắn những viên tròn thủy tinh.", "Trò chơi dân gian giúp các em rèn sự khéo léo.", "Tôi cầm bi."),
     ("Quầy nông sản bán nhiều loại quả vỏ xanh ruột vàng.", "Món canh hầm xương nấu kèm loại quả này rất ngọt.", "Tôi cầm bí.")),
    ("hoa", "Toi hoc hoa.", ["Tôi học hoa.", "Tôi học hóa."],
     ("Lớp cắm cây cảnh và nghệ thuật trang trí bó cúc hồng.", "Nghệ nhân hướng dẫn chọn bình cắm hoa tươi.", "Tôi học hoa."),
     ("Phòng thí nghiệm trang bị nhiều ống nghiệm và dung dịch axit.", "Học sinh thực hành phản ứng giữa các nguyên tố hóa học.", "Tôi học hóa.")),
    ("ke", "Toi nghe ke.", ["Tôi nghe kệ.", "Tôi nghe kể."],
     ("Xưởng mộc kiểm tra độ chắc chắn của giá gỗ xếp sách.", "Đồ nội thất nhiều tầng không phát ra tiếng cọt kẹt.", "Tôi nghe kệ."),
     ("Bà nội hay ôn lại những câu chuyện cổ tích ngày xưa.", "Giọng kể truyền cảm khiến bọn trẻ chăm chú lắng nghe.", "Tôi nghe kể.")),
    ("kho", "Toi thay kho.", ["Tôi thấy kho.", "Tôi thấy khó."],
     ("Công ty thuê thêm nhà xưởng rộng để chứa hàng hóa.", "Khu vực lưu trữ vật tư sắp xếp gọn gàng theo mã.", "Tôi thấy kho."),
     ("Đề thi toán nâng cao năm nay có nhiều câu phân loại.", "Học sinh cần suy nghĩ kỹ mới tìm ra lời giải đúng.", "Tôi thấy khó.")),
    ("ky", "Toi xem ky.", ["Tôi xem ký.", "Tôi xem kỹ."],
     ("Hai đối tác kiểm tra lại chữ xác nhận trên bản hợp đồng.", "Bản thỏa thuận có chữ viết tay xác nhận của giám đốc.", "Tôi xem ký."),
     ("Biên tập viên kiểm tra từng câu chữ trước khi phát hành.", "Thao tác rà soát cẩn thận giúp loại bỏ hết sai sót.", "Tôi xem kỹ.")),
    ("lo", "Toi thay lo.", ["Tôi thấy lọ.", "Tôi thấy lo."],
     ("Cửa hàng gốm sứ bày nhiều bình thủy tinh đựng gia vị.", "Chiếc bình nhỏ dùng để cắm vài nhành cúc họa mi.", "Tôi thấy lọ."),
     ("Phụ huynh hồi hộp chờ tin con trước giờ công bố điểm thi.", "Cảm giác bất an khiến mọi người đứng ngồi không yên.", "Tôi thấy lo.")),
    ("me", "Toi tim me.", ["Tôi tìm mè.", "Tôi tìm mẹ."],
     ("Tiệm bánh mua thêm hạt rang thơm bùi rắc lên bề mặt bánh rán.", "Loại hạt nhỏ màu trắng vàng dùng để ép lấy dầu ăn.", "Tôi tìm mè."),
     ("Đứa trẻ chạy quanh sân gọi người phụ nữ sinh thành ra đón.", "Gia đình quây quần bên mâm cơm ấm áp cuối tuần.", "Tôi tìm mẹ.")),
    ("mo", "Toi thay mo.", ["Tôi thấy mỏ.", "Tôi thấy mơ."],
     ("Đoàn khảo sát địa chất đi vào khu khai thác than đá vùng núi.", "Công nhân làm việc dưới hầm lò cần trang bị đèn đội đầu.", "Tôi thấy mỏ."),
     ("Đêm qua trong giấc ngủ tôi thấy mình lạc vào khu rừng cổ tích.", "Giấc chiêm bao kỳ lạ hiện lên rất rõ nét đến sáng.", "Tôi thấy mơ.")),
    ("nam", "Toi gap nam.", ["Tôi gặp nấm.", "Tôi gặp nam."],
     ("Sau cơn mưa rừng mọc lên nhiều loại thực vật thân mũ.", "Món lẩu gà ăn kèm rất hợp vị và bổ dưỡng.", "Tôi gặp nấm."),
     ("Lớp học kỹ thuật có đa số học sinh giới tính trai tham gia.", "Các bạn trẻ tập trung ở sân bóng đá trường.", "Tôi gặp nam.")),
    ("no", "Toi het no.", ["Tôi hết nợ.", "Tôi hết no."],
     ("Khách hàng đã thanh toán đầy đủ khoản tiền vay ngân hàng.", "Số tiền vay mượn trước đó được hoàn trả đúng hạn.", "Tôi hết nợ."),
     ("Sau khi đi bộ hai tiếng bụng tôi bắt đầu thấy đói trở lại.", "Bữa cơm trưa đã tiêu hóa hết vào buổi chiều.", "Tôi hết no.")),
    ("pha", "Toi qua pha.", ["Tôi qua phà.", "Tôi qua phá."],
     ("Chiếc thuyền chở ô tô và hành khách băng qua dòng sông rộng.", "Bến sông tấp nập xe cộ chờ đến lượt sang bờ bên kia.", "Tôi qua phà."),
     ("Công nhân dùng búa lớn đập bỏ bức tường gạch cũ kỹ.", "Khu nhà xuống cấp được tháo dỡ để xây mới.", "Tôi qua phá.")),
    ("qua", "Toi mang qua.", ["Tôi mang quà.", "Tôi mang quả."],
     ("Ngày sinh nhật bạn bè gửi nhiều hộp bọc giấy nơ chúc mừng.", "Món kỷ niệm nhỏ gói ghém tình cảm chân thành.", "Tôi mang quà."),
     ("Mùa hè vườn cây sai trĩu trái chín mọng ngọt lịm.", "Nông dân thu hoạch nông sản tươi đóng thùng chuyển đi.", "Tôi mang quả.")),
    ("san", "Toi quet san.", ["Tôi quét sàn.", "Tôi quét sân."],
     ("Nhân viên vệ sinh lau sạch bụi bẩn trên mặt gỗ lát nền nhà.", "Bề mặt phẳng trong phòng sáng bóng sau khi lau dọn.", "Tôi quét sàn."),
     ("Khoảng đất lát gạch trước nhà đầy lá rụng sau cơn gió.", "Buổi sáng cả lớp quét dọn khoảng trống giữa trường học.", "Tôi quét sân.")),
    ("sau", "Toi dem sau.", ["Tôi đếm sâu.", "Tôi đếm sáu."],
     ("Bác nông dân kiểm tra lá rau để bắt loài côn trùng gây hại.", "Sinh vật nhỏ màu xanh thường ăn trụi chồi non.", "Tôi đếm sâu."),
     ("Bảng điểm có sáu môn học đạt loại giỏi trong học kỳ.", "Số thứ tự đứng liền sau số năm trên đồng hồ.", "Tôi đếm sáu.")),
    ("ta", "Toi viet ta.", ["Tôi viết tả.", "Tôi viết tã."],
     ("Bài tập làm văn yêu cầu miêu tả chi tiết phong cảnh quê hương.", "Học sinh dùng nhiều tính từ gợi hình ảnh sinh động.", "Tôi viết tả."),
     ("Nhân viên cửa hàng ghi nhãn lên gói khăn quấn mềm mại cho trẻ sơ sinh.", "Vật dụng chăm sóc em bé được đóng gói gọn gàng.", "Tôi viết tã.")),
    ("tay", "Toi xem tay.", ["Tôi xem tây.", "Tôi xem tay."],
     ("Nhà báo giới thiệu phong tục và ẩm thực các nước châu Âu.", "Du khách nước ngoài tham quan phố cổ Hà Nội.", "Tôi xem tây."),
     ("Bác sĩ kiểm tra cổ tay và các ngón cầm nắm của bệnh nhân.", "Đôi bàn tay khéo léo của nghệ nhân gốm sứ.", "Tôi xem tay.")),
    ("nghe", "Toi chon nghe.", ["Tôi chọn nghe.", "Tôi chọn nghề."],
     ("Khán giả thích thưởng thức những bản nhạc cổ điển qua tai nghe.", "Âm thanh trong trẻo giúp người dùng thư giãn.", "Tôi chọn nghe."),
     ("Sinh viên năm cuối định hướng con đường sự nghiệp tương lai.", "Nhiều bạn trẻ yêu thích công việc lập trình phần mềm.", "Tôi chọn nghề.")),
    ("than", "Toi thay than.", ["Tôi thấy thân.", "Tôi thấy than."],
     ("Cây cổ thụ có phần trụ gỗ to lớn vững chãi giữa sân trường.", "Bác sĩ kiểm tra phần cơ thể từ cổ xuống chân.", "Tôi thấy thân."),
     ("Bếp nướng dùng nhiên liệu màu đen cháy đượm suốt buổi tối.", "Khu mỏ khai thác khối khoáng sản rắn tạo nhiệt lượng lớn.", "Tôi thấy than.")),
    ("thanh", "Toi gap thanh.", ["Tôi gặp thánh.", "Tôi gặp thành."],
     ("Khách hành hương đến viếng ngôi đền thờ bậc hiển linh xưa.", "Truyền thuyết kể về nhân vật có công lớn với dân làng.", "Tôi gặp thánh."),
     ("Đợt nghỉ lễ bạn bè hẹn nhau tại trung tâm đô thị đông đúc.", "Phố xá nhộn nhịp ánh đèn cao tầng về đêm.", "Tôi gặp thành.")),
    ("thoi", "Toi bo thoi.", ["Tôi bỏ thời.", "Tôi bỏ thói."],
     ("Nhà sử học ghi chép sự chuyển giao qua từng triều đại cũ.", "Giai đoạn lịch sử ấy đã lùi vào quá khứ.", "Tôi bỏ thời."),
     ("Mọi người nên rèn luyện nề nếp tốt và tránh tập tính xấu.", "Hành vi thiếu lịch sự nơi công cộng cần được chấn chỉnh.", "Tôi bỏ thói.")),
    ("tinh", "Toi giu tinh.", ["Tôi giữ tỉnh.", "Tôi giữ tình."],
     ("Người lái xe uống cà phê để đầu óc luôn tỉnh táo suốt chặng đường.", "Trạng thái minh mẫn giúp xử lý tình huống giao thông an toàn.", "Tôi giữ tỉnh."),
     ("Đôi bạn trẻ trân trọng tình cảm gắn bó suốt những năm đại học.", "Sự quan tâm chân thành giúp mối quan hệ thêm bền chặt.", "Tôi giữ tình.")),
    ("to", "Toi lay to.", ["Tôi lấy tờ.", "Tôi lấy tô."],
     ("Học sinh nộp bản giấy đơn xin nghỉ học có chữ ký phụ huynh.", "Tờ phiếu đăng ký thông tin cần điền đầy đủ hai mặt.", "Tôi lấy tờ."),
     ("Nhà bếp xếp gọn hàng bát sứ trắng cỡ lớn lên giá đỡ.", "Đĩa và chén ăn cơm được tráng nước sôi sạch sẽ.", "Tôi lấy tô.")),
    ("tra", "Toi mang tra.", ["Tôi mang trả.", "Tôi mang trà."],
     ("Khách hàng mang tiền đến thanh toán hóa đơn còn nợ.", "Khoản vay đến kỳ hạn cần hoàn lại cho chủ nợ.", "Tôi mang trả."),
     ("Buổi sáng ông mang ấm nước lá xanh thơm ngát ra bàn uống.", "Đồi chè xanh mướt trên cao nguyên cho lá thu hoạch quanh năm.", "Tôi mang trà.")),
    ("tu", "Toi nhin tu.", ["Tôi nhìn tủ.", "Tôi nhìn tù."],
     ("Áo sơ mi mùa hè được treo ngăn nắp trong ngăn gỗ phòng ngủ.", "Hộc đồ có cánh khóa cẩn thận để cất giữ tài liệu.", "Tôi nhìn tủ."),
     ("Trại giam tổ chức cho gia đình đến thăm phạm nhân đang cải tạo.", "Người vi phạm pháp luật phải chấp hành án phạt giam giữ.", "Tôi nhìn tù.")),
    ("va", "Toi biet va.", ["Tôi biết vá.", "Tôi biết vả."],
     ("Thợ sửa xe dùng miếng cao su bịt kín lỗ thủng trên lốp xe đạp.", "Áo rách một miếng nhỏ ở tay cần khâu lại cho gọn.", "Tôi biết vá."),
     ("Quán bún đậu có đĩa quả sung muối chua giòn ăn kèm rất ngon.", "Loại quả mọc thành chùm sát thân cây hay dùng làm gỏi.", "Tôi biết vả.")),
    ("ve", "Toi thich ve.", ["Tôi thích vẽ.", "Tôi thích vé."],
     ("Họa sĩ nhí dùng bút chì màu phác họa bức tranh phong cảnh.", "Lớp mỹ thuật cuối tuần hướng dẫn cách pha màu nước.", "Tôi thích vẽ."),
     ("Hành khách sưu tầm thẻ lên tàu điện trên cao và vé xem phim.", "Chiếc thẻ vào cửa rạp hát có in số ghế rất đẹp.", "Tôi thích vé.")),
    ("vo", "Toi nho vo.", ["Tôi nhớ vỏ.", "Tôi nhớ vợ."],
     ("Trước khi ăn táo mọi người nhớ gọt sạch lớp màng bên ngoài.", "Lớp bọc cứng của hạt đậu rơi đầy trên mặt bàn.", "Tôi nhớ vỏ."),
     ("Người chồng đi công tác xa luôn mong ngóng người bạn đời ở nhà.", "Hai người bạn đời cùng nhau chăm lo tổ ấm gia đình nhỏ.", "Tôi nhớ vợ.")),
    ("xa", "Toi ve xa.", ["Tôi về xã.", "Tôi về xa."],
     ("Ủy ban nhân dân cấp cơ sở nông thôn tổ chức họp bàn xây dựng đường.", "Chính quyền địa phương triển khai mô hình nông thôn mới.", "Tôi về xã."),
     ("Nhà cậu ấy cách trung tâm thành phố hơn hai mươi cây số đường đồi.", "Khoảng cách địa lý khiến việc đi lại mất nhiều thời gian.", "Tôi về xa.")),
    ("xe", "Toi thay xe.", ["Tôi thấy xé.", "Tôi thấy xe."],
     ("Cuốn vở cũ bị giật rách mất vài trang giấy cuối cùng.", "Mảnh giấy thông báo bị xé đôi bỏ vào thùng rác.", "Tôi thấy xé."),
     ("Bến buýt đông người chờ lên phương tiện giao thông công cộng.", "Đoạn đường cao tốc cho phép ô tô chạy tốc độ tối đa tám mươi.", "Tôi thấy xe.")),
    ("xoa", "Toi can xoa.", ["Tôi cần xóa.", "Tôi cần xoa."],
     ("Biên tập viên loại bỏ những dòng chữ thừa trong văn bản nháp.", "Phím xóa trên bàn phím giúp sửa nhanh lỗi gõ sai.", "Tôi cần xóa."),
     ("Nhân viên massage nhẹ nhàng day bóp vùng vai gáy giảm mỏi.", "Bàn tay vuốt nhẹ lên trán đứa trẻ giúp bé dễ ngủ.", "Tôi cần xoa.")),
    ("duong", "Toi gap duong.", ["Tôi gặp đường.", "Tôi gặp dượng."],
     ("Người đi bộ đi đúng vạch kẻ trắng qua tuyến phố đông đúc.", "Đoạn phố mới trải nhựa phẳng lì rất dễ di chuyển.", "Tôi gặp đường."),
     ("Gia đình tụ họp mừng sinh nhật người chồng của cô ruột.", "Bác trai họ hàng bên ngoại từ miền Nam ra chơi dịp Tết.", "Tôi gặp dượng.")),
    ("hang", "Toi thay hang.", ["Tôi thấy hàng.", "Tôi thấy hang."],
     ("Khách đặt đơn trực tuyến chờ nhân viên giao kiện đồ gia dụng.", "Siêu thị nhập về nhiều mặt hàng tiêu dùng thiết yếu.", "Tôi thấy hàng."),
     ("Đoàn thám hiểm mang đèn pin bước vào động đá vôi sâu thẳm.", "Vách đá tự nhiên trong núi có nhiều nhũ đá kỳ thú.", "Tôi thấy hang.")),
    ("khoa", "Toi tim khoa.", ["Tôi tìm khóa.", "Tôi tìm khoa."],
     ("Người bảo vệ tìm chìa để mở ổ cửa sắt cổng chính.", "Cơ chế bảo vệ ngăn người lạ mở cửa phòng thí nghiệm.", "Tôi tìm khóa."),
     ("Sinh viên năm nhất tìm văn phòng đơn vị chuyên ngành Công nghệ thông tin.", "Giảng viên bộ môn tiếp nhận hồ sơ đăng ký đồ án của sinh viên.", "Tôi tìm khoa.")),
    ("lam", "Toi nghe lam.", ["Tôi nghe làm.", "Tôi nghe lâm."],
     ("Sáng thứ hai nhân viên văn phòng bàn kế hoạch thực hiện công việc.", "Công việc bận rộn suốt tám tiếng mỗi ngày.", "Tôi nghe làm."),
     ("Cảnh sát kiểm lâm báo cáo tình hình bảo vệ diện tích rừng phòng hộ.", "Sinh viên ngành lâm nghiệp khảo sát thảm thực vật vùng núi.", "Tôi nghe lâm.")),
    ("gio", "Toi cam gio.", ["Tôi cảm gió.", "Tôi cảm giờ."],
     ("Ban công lộng mát mỗi buổi chiều nhờ luồng không khí từ biển thổi vào.", "Cơn lốc thổi tung những chiếc lá khô bay khắp mặt sân.", "Tôi cảm gió."),
     ("Chiếc đồng hồ trên tường điểm đúng tám giờ sáng.", "Hành khách cảm nhận thời gian trôi nhanh trước giờ bay.", "Tôi cảm giờ.")),
    ("choi", "Toi chon choi.", ["Tôi chọn chơi.", "Tôi chọn chổi."],
     ("Cuối tuần nhóm bạn hẹn nhau đi dạo công viên và giải trí.", "Hoạt động thư giãn giúp mọi người giải tỏa căng thẳng.", "Tôi chọn chơi."),
     ("Cửa hàng tạp hóa bán nhiều dụng cụ quét dọn nhà cửa.", "Người lao công dùng vật dụng cán gỗ quét sạch lá rụng.", "Tôi chọn chổi.")),
    ("song", "Toi nhin song.", ["Tôi nhìn sông.", "Tôi nhìn sóng."],
     ("Cây cầu thép bắc qua dòng chảy lớn nối liền hai bờ.", "Thuyền bè tấp nập xuôi ngược trên dòng nước phù sa.", "Tôi nhìn sông."),
     ("Du khách đứng trên bãi cát ngắm từng đợt nước biển dạt vào bờ.", "Bão lớn tạo ra những con sóng cao vỗ mạnh vào kè đá.", "Tôi nhìn sóng.")),
    ("trai", "Toi den trai.", ["Tôi đến trại.", "Tôi đến trái."],
     ("Đoàn thanh niên dựng lều cắm trại ngoài bãi cỏ ven hồ.", "Khu sinh hoạt dã ngoại đông vui suốt hai ngày cuối tuần.", "Tôi đến trại."),
     ("Vườn cây ăn quả chín đỏ mọng vào mùa hè nắng ấm.", "Các loại hoa quả tươi chứa nhiều vitamin tốt cho sức khỏe.", "Tôi đến trái.")),
    ("mua", "Toi thich mua.", ["Tôi thích múa.", "Tôi thích mưa."],
     ("Đội văn nghệ biểu diễn tiết mục vũ đạo truyền thống trên sân khấu.", "Những động tác uyển chuyển nhận được tràng pháo tay cổ vũ.", "Tôi thích múa."),
     ("Bầu trời chuyển mây đen rồi trút xuống những hạt nước mát rượi.", "Người đi đường ngắm cơn mưa rào đầu mùa hạ.", "Tôi thích mưa.")),
    ("noi", "Toi nghe noi.", ["Tôi nghe nói.", "Tôi nghe nồi."],
     ("Diễn giả phát biểu rõ ràng trước hàng trăm sinh viên trong hội trường.", "Mọi người chăm chú lắng nghe lời giải thích chi tiết.", "Tôi nghe nói."),
     ("Gian hàng đồ bếp có tiếng xoong chảo inox va vào nhau lách cách.", "Cơm sôi lục bục trong nồi đất thơm dẻo rất đặc trưng.", "Tôi nghe nồi.")),
    ("den", "Toi thich den.", ["Tôi thích đèn.", "Tôi thích đen."],
     ("Căn phòng tối om bỗng sáng bừng khi bật công tắc điện.", "Ánh sáng ấm áp từ bóng led giúp đọc sách dễ chịu hơn.", "Tôi thích đèn."),
     ("Chiếc áo sơ mi màu tối rất dễ phối đồ khi đi làm.", "Màu mực đậm nét in rõ ràng trên trang giấy trắng.", "Tôi thích đen.")),
]


def expand_specs(specs, prefix: str):
    rows = []
    for grp, inp, choices, side1, side2 in specs:
        for k, (prev, nxt, tgt) in enumerate((side1, side2), 1):
            assert tgt in choices
            rows.append({
                "id": f"{prefix}-{grp}-{k}",
                "document_id": f"{prefix}-doc-{grp}-{k}",
                "ambiguity_group": grp,
                "input": inp,
                "previous": prev,
                "next": nxt,
                "choices": choices,
                "target": tgt,
            })
    return rows


def main():
    dev_rows = expand_specs(DEV_SPECS, "dev")
    test_rows = expand_specs(TEST_SPECS, "test")
    assert len(dev_rows) == 30 and len(test_rows) == 100
    assert not ({r["ambiguity_group"] for r in dev_rows} & {r["ambiguity_group"] for r in test_rows})
    assert not ({eval_form(r["input"]) for r in dev_rows} & {eval_form(r["input"]) for r in test_rows})

    (ROOT / "data/experimental/phase2/context_dev.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8"
    )
    (ROOT / "data/experimental/phase2/context_test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8"
    )
    print(f"Updated context_dev ({len(dev_rows)} rows / 15 pairs) and context_test ({len(test_rows)} rows / 50 pairs)!")


if __name__ == "__main__":
    main()
