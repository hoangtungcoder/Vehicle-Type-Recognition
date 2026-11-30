# Vehicle Type Recognition

Ứng dụng nhận dạng phương tiện giao thông bằng phân loại ảnh với bốn lớp: xe máy, ô tô, xe tải và xe buýt. Nhóm dự kiến dùng CNN transfer learning với MobileNetV2 hoặc ResNet50, có baseline HOG + SVM và web demo Streamlit. Dataset sẽ do sinh viên tự tải về sau; repository này không chứa dữ liệu.

## Cấu trúc

Xem cây thư mục trong repository. `data/raw/` chứa dataset gốc, `data/processed/` chứa dữ liệu đã chia, `models/` chứa model, `src/` chứa mã xử lý, `app/` chứa demo, còn `report/` chứa khung báo cáo.

## Cài môi trường

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Thứ tự chạy dự kiến

1. Đặt Vehicle Images Dataset vào `data/raw/` và kiểm tra nhãn.
2. Chạy bước làm sạch, chia dữ liệu và thống kê bằng `src/dataset.py` sau khi các stub được hiện thực.
3. Chạy tiền xử lý và huấn luyện model trong `src/train.py`.
4. Đánh giá bằng `src/evaluate.py`, chạy baseline bằng `src/baseline.py` và kiểm tra độ bền vững bằng `src/robustness.py`.
5. Chạy demo bằng `streamlit run app/app.py`.

## Quy ước dùng chung

- Ảnh đầu vào: `224x224`, 3 kênh RGB.
- Thứ tự lớp cố định: `["xe_may", "o_to", "xe_tai", "xe_buyt"]`.
- Dataset gốc: `data/raw/`; dữ liệu đã chia: `data/processed/{train,val,test}/<ten_lop>/`.
- Model gốc: `models/model_base.h5`; model cải tiến: `models/model_improved.h5`.
- Tỉ lệ chia: `70/15/15`, seed `42`.
- Tất cả tham số dùng chung nằm trong `config.py`; các module khác import từ đó.

## Làm việc nhóm

Mỗi người làm trên một nhánh: `feature/a`, `feature/b`, `feature/c`. Commit nhỏ, có nội dung rõ ràng; không commit dữ liệu, file model `.h5` hoặc môi trường ảo. Phân công chi tiết nằm trong [PHAN_CONG.md](PHAN_CONG.md).

## Trạng thái

Đây là khung khởi tạo. Các hàm trong `src/` và `app/app.py` hiện là stub, chưa có thuật toán thật và chưa có kết quả thực nghiệm.
