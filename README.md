# Tái hiện FINCH: Efficient Parameter-free Clustering Using First Neighbor Relations

Đồ án môn **Phân cụm và ứng dụng**. Nhóm đọc hiểu, phân tích và tái hiện thực nghiệm của bài báo:

> M. S. Sarfraz, V. Sharma, R. Stiefelhagen. *Efficient Parameter-free Clustering Using First Neighbor Relations.* CVPR 2019, tr. 8934–8943. Bản PDF: [`paper/paper.pdf`](paper/paper.pdf).

Báo cáo: [`Report.pdf`](Report.pdf) *(sẽ cập nhật)*

## Thành viên và phân công

| Họ tên | MSSV | Công việc chính |
| --- | --- | --- |
| *(điền)* | *(điền)* | Cài đặt `src/`, notebook 01–02, theo dõi W&B, Chương 4 |
| *(điền)* | *(điền)* | Chương 1–3 (phần A), notebook 03 (dữ liệu mới), sơ đồ TikZ |
| Cả nhóm | | Chương 5, README, xuất bản Molab, duyệt chéo |

## Cài đặt

```bash
git clone <link repo>
cd <tên repo>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                           # 138 test, khoảng 5 giây
```

## Chạy notebook

```bash
marimo edit notebooks/01_main_experiments.py   # chỉnh sửa
marimo run  notebooks/01_main_experiments.py   # chỉ chạy
```

## Bảng ánh xạ notebook

| Notebook | Nội dung | Molab | W&B |
| --- | --- | --- | --- |
| `01_main_experiments.py` | Tái hiện Bảng 2 (NMI) và Bảng 5 (thời gian chạy) | *(sẽ cập nhật)* | *(sẽ cập nhật)* |
| `02_ablation_study.py` | Liên kết theo tâm so với single linkage; ngưỡng ẩn; Euclid so với cosine | *(sẽ cập nhật)* | *(sẽ cập nhật)* |
| `03_new_dataset.py` | FINCH trên tập dữ liệu mới | *(sẽ cập nhật)* | *(sẽ cập nhật)* |

Project W&B của nhóm: *(sẽ cập nhật)*

## Cấu trúc mã nguồn

| Tệp | Nội dung |
| --- | --- |
| `src/model.py` | Cài đặt FINCH từ đầu: `first_neighbors`, `adjacency_matrix` (Phương trình 1), `finch` (Thuật toán 1), `required_clusters` (Thuật toán 2) |
| `src/metrics.py` | ACC (ghép Hungarian), NMI, ARI, Silhouette, Davies–Bouldin, Calinski–Harabasz |
| `src/utils.py` | Seed, đo thời gian, chọn phân hoạch (theo số cụm thật hoặc Silhouette), bảng theo mức |
| `tests/` | Kiểm thử tính chất lý thuyết và đối chiếu với mã gốc |

### Lưu ý về mã gốc

Mã gốc của tác giả (`finch-clust`) **không** được dùng trong cài đặt. Nó chỉ được import trong `tests/test_reference.py` để đối chiếu, đúng quy định của đề. Ở chế độ theo bài báo, bản của nhóm cho kết quả trùng khớp từng phân hoạch với mã gốc trên 5 bộ dữ liệu kiểm thử, với cả khoảng cách Euclid và cosine.

## Dữ liệu

Hướng dẫn tải dữ liệu sẽ được bổ sung khi làm notebook 01 (Mice Protein, REUTERS-10k, STL-10, MNIST).
