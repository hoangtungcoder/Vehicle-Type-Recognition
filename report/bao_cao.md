# Báo cáo đồ án: Vehicle Type Recognition

> Đây là khung báo cáo. Các mục có `[CẦN BỔ SUNG]` phải được điền từ quá trình làm thật, số liệu thật và tài liệu đã kiểm chứng.

## 1. Giới thiệu

*Phụ trách: B, phối hợp cả nhóm.* Nêu bài toán phân loại bốn lớp, phạm vi, mục tiêu và giới hạn của đồ án.

### 1.1 Bối cảnh và động lực

[CẦN BỔ SUNG: nội dung và dẫn chứng]

### 1.2 Mục tiêu và phạm vi

[CẦN BỔ SUNG: mục tiêu đo được, phần không làm]

## 2. Cơ sở lý thuyết xử lý ảnh

*Phụ trách: B, A bổ sung phần CNN.* Trình bày ảnh RGB, resize/chuẩn hóa, CNN, transfer learning, HOG, SVM và các độ đo.

[CẦN BỔ SUNG: nội dung, công thức và nguồn trích dẫn]

## 3. Phương pháp đề xuất

*Phụ trách: B; A và C cung cấp chi tiết triển khai.*

### 3.1 Pipeline

[CẦN BỔ SUNG: sơ đồ và mô tả các bước]

### 3.2 Tiền xử lý và augmentation

[CẦN BỔ SUNG: lựa chọn, tham số và lý do]

### 3.3 Mô hình

[CẦN BỔ SUNG: backbone, head, loss, optimizer và tham số]

### 3.4 Cải tiến

[CẦN BỔ SUNG: class weight, augmentation hoặc fine-tune đã chọn]

## 4. Thực nghiệm

*Phụ trách: A và B; C cung cấp baseline/demo.*

### 4.1 Dữ liệu và thiết lập

[CẦN BỔ SUNG: nguồn dataset, số ảnh thật theo lớp, cách chia 70/15/15, seed 42]

### 4.2 Độ đo

[CẦN BỔ SUNG: Accuracy, Precision, Recall, F1, FPS và cách tính]

### 4.3 Kết quả và so sánh baseline

[CẦN BỔ SUNG: bảng số liệu thật, HOG + SVM, model gốc, model cải tiến]

### 4.4 Độ bền vững

[CẦN BỔ SUNG: ánh sáng, nhiễu, mờ, xoay, độ phân giải thấp]

### 4.5 Ablation

[CẦN BỔ SUNG: bỏ augmentation, cân bằng histogram, transfer learning]

## 5. Kết luận và hướng phát triển

*Phụ trách: B, cả nhóm kiểm tra.* Nêu kết luận dựa trên số liệu, hạn chế và hướng đếm số lượng từng loại xe nếu còn thời gian.

[CẦN BỔ SUNG: kết luận và hạn chế cụ thể]

## 6. Tài liệu tham khảo

*Phụ trách: B.* Xem [references.md](references.md).
