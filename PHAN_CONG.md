# PHÂN CÔNG ĐỒ ÁN

## Phần 1: Tổng quan phân công theo phiếu chấm

| Người | Vai trò | Mục phụ trách | Điểm tính |
|---|---|---|---|
| A | Mô hình lõi + thực nghiệm chính | 1.3, 2.2, 2.3, 3.2, 3.5 | 110 |
| B | Pipeline, tiền xử lý, độ bền vững, lý thuyết | 1.1, 1.2, 2.5, 3.1, 3.4 | 105 |
| C | Dữ liệu, baseline, cải tiến, demo | 1.4, 1.5, 2.1, 2.4, 3.3 | 105 |

Ghi chú: mỗi sinh viên tối đa 40 điểm mỗi phần; A nhận 45 điểm ở phần 2 và phần 3 nhưng chỉ tính 40.

## Phần 2: Bảng công việc chi tiết

### Tuần 1 (01/12 – 07/12)

| # | Người | Mục | Việc cần làm | Deadline | Sản phẩm bàn giao | Phụ thuộc | Trạng thái |
|---:|---|---|---|---|---|---|---|
| 1 | C | 2.1 | Tải dataset, kiểm tra nhãn, xóa ảnh lỗi/trùng, thống nhất tên 4 lớp. | 02/12 | `data/raw/` sạch, danh sách số ảnh mỗi lớp. | - | [ ] Chưa làm |
| 2 | C | 2.1 | Chia train/val/test 70/15/15, vẽ biểu đồ phân bố lớp. | 03/12 | `data/processed/`, biểu đồ, bảng thống kê. | #1 | [ ] Chưa làm |
| 3 | A | 1.3 | Dựng code CNN transfer learning, chạy thử trên tập con nhỏ. | 03/12 | `src/train.py` chạy được. | - | [ ] Chưa làm |
| 4 | B | 1.1 | Phân tích ảnh đầu vào (nguồn, kích thước, kênh màu, điều kiện chụp), vẽ sơ đồ pipeline. | 03/12 | Sơ đồ pipeline, đoạn mô tả. | #2 | [ ] Chưa làm |
| 5 | B | 1.2 | Cài module tiền xử lý: resize, chuẩn hóa, cân bằng histogram, khử nhiễu, augmentation. | 05/12 | `src/preprocess.py`, ảnh trước/sau, giải thích lý do chọn. | #4 | [ ] Chưa làm |
| 6 | A | 1.3 | Huấn luyện đầy đủ, chỉnh learning rate/batch size/epoch. | 06/12 | `models/model_base.h5`, log huấn luyện. | #2, #5 | [ ] Chưa làm |
| 7 | C | 2.4 | Cài baseline HOG + SVM, huấn luyện và đo kết quả. | 06/12 | `src/baseline.py`, bảng kết quả baseline. | #2 | [ ] Chưa làm |
| 8 | A | 1.3 | Viết ghi chú nguyên lý (tích chập, pooling, softmax) và ý nghĩa tham số. | 07/12 | Ghi chú cho báo cáo. | #6 | [ ] Chưa làm |
| 9 | Cả nhóm | - | Họp mốc, chốt giao diện giữa các module. | 07/12 | Biên bản ngắn. | #1–#8 | [ ] Chưa làm |

### Tuần 2 (08/12 – 14/12)

| # | Người | Mục | Việc cần làm | Deadline | Sản phẩm bàn giao | Phụ thuộc | Trạng thái |
|---:|---|---|---|---|---|---|---|
| 10 | A | 2.2 | Đánh giá trên tập test: Accuracy, Precision/Recall/F1 từng lớp, FPS. | 09/12 | Bảng số liệu. | #6 | [ ] Chưa làm |
| 11 | C | 1.4 | Cải tiến mô hình (class weight, augmentation mạnh hơn hoặc fine-tune thêm tầng), huấn luyện lại. | 11/12 | `models/model_improved.h5`, mô tả điểm khác. | #6, #10 | [ ] Chưa làm |
| 12 | A | 2.3 | Ma trận nhầm lẫn, ảnh dự đoán đúng/sai, phân tích nguyên nhân sai. | 11/12 | Hình ma trận nhầm lẫn, 6–10 ảnh minh họa, đoạn phân tích. | #10 | [ ] Chưa làm |
| 13 | B | 2.5 | Thử độ bền vững: ánh sáng, nhiễu, mờ, xoay, độ phân giải thấp. | 11/12 | Bảng độ chính xác theo điều kiện. | #6 | [ ] Chưa làm |
| 14 | B | 2.5 | Ablation: bỏ augmentation, bỏ cân bằng histogram, bỏ transfer learning. | 13/12 | Bảng ablation và nhận xét. | #13 | [ ] Chưa làm |
| 15 | C | 2.4 | So sánh baseline, mô hình gốc, mô hình cải tiến. | 13/12 | Bảng so sánh, nhận xét. | #7, #10, #11 | [ ] Chưa làm |
| 16 | B | 3.1 | Viết nháp chương Giới thiệu và Cơ sở lý thuyết. | 14/12 | Bản nháp 2 chương. | #8 | [ ] Chưa làm |
| 17 | Cả nhóm | - | Họp mốc, chốt toàn bộ số liệu, không chạy lại thực nghiệm sau mốc này. | 14/12 | Số liệu cuối. | #10–#15 | [ ] Chưa làm |

### Tuần 3 (15/12 – 21/12)

| # | Người | Mục | Việc cần làm | Deadline | Sản phẩm bàn giao | Phụ thuộc | Trạng thái |
|---:|---|---|---|---|---|---|---|
| 18 | C | 1.5 | Web demo Streamlit: tải ảnh, hiện loại xe, xác suất từng lớp, ảnh sau tiền xử lý. | 17/12 | `app/app.py` chạy được, ảnh chụp màn hình. | #11 | [ ] Chưa làm |
| 19 | C | 3.3 | Gom và đánh số hình, bảng, sơ đồ, có chú thích. | 17/12 | Bộ hình/bảng đã đánh số, cập nhật `figures_index.md`. | #17 | [ ] Chưa làm |
| 20 | B | 3.1 | Viết chương Phương pháp, Thực nghiệm, Kết luận và hướng phát triển. | 18/12 | Bản nháp các chương. | #17, #19 | [ ] Chưa làm |
| 21 | B | 3.4 | Làm tài liệu tham khảo IEEE/APA, kiểm tra trích dẫn trong nội dung. | 18/12 | `references.md`, trích dẫn đã chèn. | #20 | [ ] Chưa làm |
| 22 | A | 3.2 | Viết phần thể hiện quá trình khảo sát, xây dựng, đánh giá giải pháp. | 18/12 | Phần nội dung đã chèn vào báo cáo. | #17 | [ ] Chưa làm |
| 23 | Cả nhóm | - | Đọc chéo (A đọc phần B, B đọc phần C, C đọc phần A), ghi lỗi sai và số liệu lệch. | 19/12 | Danh sách lỗi cần sửa. | #20–#22 | [ ] Chưa làm |
| 24 | A | 3.5 | Gộp báo cáo, chỉnh định dạng theo quy định, soát lỗi chính tả. | 20/12 | File báo cáo cuối (Word/PDF). | #23 | [ ] Chưa làm |
| 25 | Cả nhóm | - | Chạy thử demo trên máy khác, kiểm tra đủ file, nộp. | 21/12 | Đồ án hoàn thiện: báo cáo + source code + model + demo. | #24 | [ ] Chưa làm |

## Phần 3: Điểm dễ trễ và cách xử lý

- #2 (C chia dữ liệu) chặn A và B; #6 (A huấn luyện) chặn #10, #11, #13. Hai việc này phải đúng hạn.
- Họp mốc 07/12 và 14/12 rà từng dòng trong bảng; việc chưa xong thì chốt người hỗ trợ ngay hôm đó.

## Phần 4: Quy ước dùng chung

- Kích thước ảnh đầu vào: 224x224, 3 kênh RGB.
- Thứ tự lớp cố định: `["xe_may", "o_to", "xe_tai", "xe_buyt"]`.
- Đường dẫn: dataset gốc `data/raw/`, dataset đã chia `data/processed/{train,val,test}/<ten_lop>/`, mô hình gốc `models/model_base.h5`, mô hình cải tiến `models/model_improved.h5`.
- Tỉ lệ chia dữ liệu: 70/15/15, seed = 42.
- Tất cả tham số nằm trong một file `config.py`, các file khác import từ đây.

## Phần 5: Checklist nộp bài

- [ ] Báo cáo (Word/PDF)
- [ ] Source code
- [ ] `models/`
- [ ] Demo chạy được
- [ ] Hình/bảng đã đánh số
- [ ] Tài liệu tham khảo
- [ ] Kiểm tra đạo văn
- [ ] Mỗi thành viên ký tên theo phiếu chấm
