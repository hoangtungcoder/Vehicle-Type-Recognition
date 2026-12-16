# Danh mục hình và bảng

| Số hiệu (Hình/Bảng) | Nội dung | File nguồn | Người làm | Đã chèn vào báo cáo |
|---|---|---|---|---|
| Hình 1 | Biểu đồ phân bố số lượng ảnh theo 4 lớp và theo tập Train / Val / Test (70/15/15) | `results/figures/dataset_class_distribution.png` | C | [ ] |
| Hình 2 | Ma trận nhầm lẫn mô hình baseline HOG + LinearSVC trên tập test | `results/figures/baseline_confusion_matrix.png` | C | [ ] |
| Bảng 1 | Thống kê làm sạch dữ liệu từ tập gốc sang tập đã xử lý | `results/tables/dataset_cleaning_summary.csv` | C | [ ] |
| Bảng 2 | Phân bố số lượng ảnh theo lớp, tập Train / Val / Test và trọng số lớp (`class_weight`) | `results/tables/dataset_distribution.csv` | C | [ ] |
| Bảng 3 | Báo cáo kết quả phân loại mô hình baseline HOG + LinearSVC trên tập test | `results/tables/baseline_classification_report.csv` | C | [ ] |
| Hình 3 | Biểu đồ quá trình huấn luyện (Accuracy và Loss) của CNN gốc MobileNetV2 | `results/figures/cnn_base_learning_curve.png` | A / C | [ ] |
| Hình 4 | Biểu đồ quá trình huấn luyện 2 pha (Warm-up và Fine-tune) của CNN cải tiến (`model_improved.h5`) | `results/figures/cnn_improved_learning_curve.png` | C | [ ] |
| Hình 5 | Ma trận nhầm lẫn của CNN gốc (`model_base.h5`) và CNN cải tiến (`model_improved.h5`) trên tập test | `results/figures/cnn_confusion_matrices.png` | C | [ ] |
| Hình 6 | Biểu đồ so sánh hiệu năng (tập sạch và độ bền vững) giữa 3 mô hình | `results/figures/model_comparison.png` | C | [ ] |
| Hình 7 | Giao diện Web demo Streamlit vận hành đồng thời 3 mô hình (`HOG + SVM`, `CNN gốc`, `CNN cải tiến`) | `results/figures/demo_streamlit_3models.png` | C | [ ] |
| Bảng 4 | Bảng tổng hợp so sánh 3 mô hình về Accuracy, Macro-F1 từng lớp, độ bền vững và tốc độ suy luận | `results/tables/model_comparison.csv` | C | [ ] |
