# DPC Reproduction – Clustering by Fast Search and Find of Density Peaks

Đồ án môn học **Phân cụm và ứng dụng**.

Nhóm thực hiện cài đặt lại và tái hiện thuật toán Density Peaks Clustering (DPC) dựa trên bài báo:

> A. Rodriguez, A. Laio, _Clustering by fast search and find of density peaks_, Science 344(6191), 1492–1496, 2014.

- DOI: [10.1126/science.1242072](https://doi.org/10.1126/science.1242072)
- [Bài báo gốc](https://people.sissa.it/~laio/Research/Res_clustering.php)

## 1. Giới thiệu

Dự án triển khai thuật toán DPC bằng Python và thực hiện các thí nghiệm:

| Notebook         | Nội dung                                                   |
| ---------------- | ---------------------------------------------------------- |
| `01_figure2.py`  | Tái hiện Figure 2B và 2C trên dữ liệu tổng hợp.            |
| `02_olivetti.py` | Thực nghiệm trên Olivetti Face Database (400 ảnh).         |
| `03_ablation.py` | So sánh Cutoff và Gaussian kernel trên Olivetti.           |
| `04_wine.py`     | Thực nghiệm trên bộ dữ liệu Wine (178 mẫu, 13 thuộc tính). |

## 2. Cấu trúc dự án

- `src/`: Cài đặt thuật toán DPC, xử lý khoảng cách và theo dõi thực nghiệm.
- `experiments/`: Các script chạy thực nghiệm độc lập.
- `notebooks/`: Notebook Marimo cho từng thí nghiệm.
- `data/raw/`: Dữ liệu đầu vào.
- `results/`: Kết quả CSV và hình ảnh.
- `tests/`: Các bài kiểm thử.

## 3. Cài đặt

Yêu cầu: Python 3 và Git.

Clone repository:

```bash
git clone https://github.com/anhJ04/Clustering.git
cd Clustering
```

Tạo môi trường ảo:

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Cài đặt thư viện:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Kiểm tra cài đặt:

```bash
pytest -q
```

## 4. Chuẩn bị dữ liệu

Đặt dữ liệu vào thư mục `data/raw/` theo đúng cấu trúc và định dạng được hướng dẫn trong [`data/README.md`](data/README.md).

Các bộ dữ liệu sử dụng:

- Figure 2B và 2C: dữ liệu tổng hợp từ thực nghiệm bài báo.
- Olivetti: ma trận khoảng cách giữa 400 ảnh.
- Wine: dữ liệu từ [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/109/wine).

## 5. Chạy notebook

Kích hoạt môi trường ảo trước khi chạy.

Mở notebook bằng Marimo:

```bash
# Figure 2B và 2C
marimo run notebooks/01_figure2.py

# Olivetti
marimo run notebooks/02_olivetti.py

# Ablation
marimo run notebooks/03_ablation.py

# Wine
marimo run notebooks/04_wine.py
```

Thay tên notebook tương ứng để chạy các thực nghiệm khác.

## 6. Chạy bằng Python script

Ngoài Marimo, có thể chạy các script trong thư mục `experiments/`:

```bash
# Figure 2
python -m experiments.run_figure2_dpc --clusters 5

# Olivetti
python -m experiments.olivetti --clusters 40 --kernel cutoff --neighbor-percent 2.0

# Ablation
python -m experiments.ablation_olivetti

# Wine
python -m experiments.wine
```

## 7. Theo dõi thực nghiệm bằng W&B

Dự án sử dụng [Weights & Biases](https://wandb.ai/) để lưu cấu hình, kết quả và hình ảnh thực nghiệm.

Đăng nhập:

```bash
wandb login
```

W&B Project: [DPC Reproduction](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/workspace)

Các notebook được tổ chức thành các nhóm run:

- `01-figure2`
- `02-olivetti`
- `03-ablation-olivetti`
- `04-wine`

Mã tích hợp W&B nằm trong `src/tracking.py`. Nếu không có kết nối mạng hoặc chưa đăng nhập, các thực nghiệm vẫn có thể chạy và lưu kết quả cục bộ.

## 8. Kết quả đầu ra

Sau khi chạy thực nghiệm:

- Bảng kết quả được lưu trong `results/data/`.
- Hình ảnh trực quan hóa được lưu trong `results/figures/`.

## 9. Tài nguyên

- **GitHub:** https://github.com/anhJ04/Clustering.git
- **W&B:** [DPC Reproduction](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/workspace)
- **Báo cáo:** `Report.pdf`

## 10. Thành viên

| STT | Họ và tên          | MSSV     |
| --: | ------------------ | -------- |
|   1 | Nguyễn Thanh Trọng | 24127136 |
|   2 | Nguyễn Lê Thanh An | 24127269 |
