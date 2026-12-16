# Tái hiện DPC: Clustering by Fast Search and Find of Density Peaks

Đồ án môn **Phân cụm và ứng dụng**. Nhóm đọc hiểu, cài đặt lại và tái hiện thực nghiệm của bài báo:

> A. Rodriguez, A. Laio. _Clustering by fast search and find of density peaks._ Science 344(6191), 1492–1496, 2014. DOI: [10.1126/science.1242072](https://doi.org/10.1126/science.1242072). Bản PDF: [`paper/paper.pdf`](paper/paper.pdf).

## Cài đặt

```bash
git clone <link repo>
cd <tên repo>
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Trước khi chạy notebook, đặt dữ liệu vào `data/raw/` theo hướng dẫn trong [`data/README.md`](data/README.md).

## Chạy notebook

```bash
marimo edit notebooks/01_figure2.py   # chỉnh sửa
marimo run  notebooks/01_figure2.py   # chỉ chạy
```

## Bảng ánh xạ notebook

| Notebook         | Nội dung                                                                                   | Molab           | W&B                                     |
| ---------------- | ------------------------------------------------------------------------------------------ | --------------- | --------------------------------------- |
| `01_figure2.py`  | Tái hiện Hình 2B, 2C: dữ liệu tổng hợp 4000 và 1000 điểm, 5 cụm, decision graph, core/halo | _(sẽ cập nhật)_ | nhóm `01-figure2` (chưa chạy)           |
| `02_olivetti.py` | Tái hiện Hình 4: Olivetti Face Database (400 ảnh)                                          | _(sẽ cập nhật)_ | nhóm `02-olivetti` (chưa chạy)          |
| `03_ablation.py` | Ablation: hàm mật độ cutoff so với Gaussian, theo các mức `neighbor_percent` 1–3%          | _(sẽ cập nhật)_ | nhóm `03-ablation-olivetti` (chưa chạy) |
| `04_wine.py`     | Dữ liệu mới: UCI Wine (178 mẫu, 13 thuộc tính, 3 lớp)                                      | _(sẽ cập nhật)_ | nhóm `04-wine`                          |

Project W&B của nhóm: [thanhan0404-hcmus/dpc-reproduction](https://forge.coreweave.com/wandb/thanhan0404-hcmus/dpc-reproduction/workspace). Mỗi notebook ghi vào một nhóm run (`01-figure2`, `02-olivetti`, `03-ablation-olivetti`, `04-wine`). Mỗi cấu hình (ví dụ cutoff / Gaussian) là một run riêng, kèm một run `*-summary` chứa bảng kết quả đầy đủ và hình.

### Ghi kết quả lên W&B

Ô cuối của mỗi notebook tự ghi kết quả lên W&B (mã ở `src/tracking.py`).

```bash
wandb login                      # một lần trên mỗi máy
**W&B Project:** https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction

### Chi tiết các W&B Runs để đối chiếu kết quả

| Notebook | Tên Run | Link W&B | Cấu hình (`kernel`, `%`, `dc`) | Kết quả chính |
| :--- | :--- | :--- | :--- | :--- |
| `01_figure2` | `fig2b` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/1b8153iu) | `cutoff`, `2%`, `dc=0.033262` | `clusters=5`, `core=2942`, `halo=1058` |
| `01_figure2` | `fig2c` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/qmox4p0q) | `cutoff`, `2%`, `dc=0.032148` | `clusters=5`, `core=1000`, `halo=0` |
| `02_olivetti` | `olivetti-cutoff` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/62bm93ns) | `cutoff`, `2%`, `dc=0.196798` | `clusters=40`, `core=46`, `halo=354` |
| `03_ablation` | `olivetti-cutoff-1pct` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/7kl9go77) | `cutoff`, `1%`, `dc=0.149899` | `core=130`, `halo=270`, `silhouette=0.1908` |
| `03_ablation` | `olivetti-gaussian-1pct` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/4a70pd7w) | `gaussian`, `1%`, `dc=0.149899` | `core=29`, `halo=371`, `silhouette=-0.0257` |
| `03_ablation` | `olivetti-cutoff-2pct` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/jajjz0fa) | `cutoff`, `2%`, `dc=0.196798` | `core=46`, `halo=354`, `silhouette=0.1582` |
| `03_ablation` | `olivetti-gaussian-2pct` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/fr27hnri) | `gaussian`, `2%`, `dc=0.196798` | `core=0`, `halo=400`, `silhouette=0.0151` |
| `03_ablation` | `olivetti-cutoff-3pct` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/t89iy7ax) | `cutoff`, `3%`, `dc=0.220200` | `core=30`, `halo=370`, `silhouette=0.1523` |
| `03_ablation` | `olivetti-gaussian-3pct` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/1k1js0c5) | `gaussian`, `3%`, `dc=0.220200` | `core=0`, `halo=400`, `silhouette=-0.0161` |
| `04_wine` | `wine-cutoff` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/cjm9hwci) | `cutoff`, `2%`, `dc=2.120499` | `core=73`, `halo=105`, `silhouette=0.2755`, `ARI=0.8471`, `NMI=0.8347` |
| `04_wine` | `wine-gaussian` | [Link](https://forge.coreweave.com/wandb/hs-nguyenthanhtrong-university/dpc-reproduction/runs/nhnh3ajc) | `gaussian`, `2%`, `dc=2.120499` | `core=55`, `halo=123`, `silhouette=0.1617`, `ARI=0.4989`, `NMI=0.5794` |
Nếu chưa đăng nhập hoặc mất mạng, notebook vẫn chạy hết và chỉ in cảnh báo.

## Cấu trúc mã nguồn

| Thư mục / tệp | Nội dung |
| --- | --- |
| `src/dpc.py` | Cài đặt DPC từ đầu: mật độ cục bộ ρ (Phương trình 1, nhân cutoff hoặc Gaussian), khoảng cách δ (Phương trình 2), chọn tâm theo γ = ρδ, gán nhãn, tách core/halo |
| `src/distances.py` | Ma trận khoảng cách, kiểm tra tính hợp lệ, đọc/ghi ma trận |
| `src/tracking.py` | Ghi kết quả và hình của notebook lên W&B |
| `experiments/` | Bản script của các thí nghiệm (chạy không cần marimo) và nháp phân tích kết quả (`*.txt`) |
| `results/data/`, `results/figures/` | Bảng kết quả (CSV) và hình do notebook sinh ra |
| `tests/` | Kiểm thử cho `src/` |

## Yêu cầu nộp của đề

- [x] Tự cài thuật toán phân cụm chính
- [x] Mỗi thí nghiệm một notebook marimo
- [ ] Tái hiện ít nhất 2 thực nghiệm quan trọng của bài, so sánh và giải thích sai lệch
- [x] Ablation study
- [x] Thực nghiệm trên dataset mới
- [ ] Ít nhất 3 metric phù hợp cho mỗi thí nghiệm
- [x] Theo dõi thí nghiệm bằng W&B (đã có mã cho cả 4 notebook; `04_wine` đã ghi, 01–03 cần chạy lại trên máy có dữ liệu)
- [ ] Xuất bản notebook lên Molab
- [ ] Báo cáo chuẩn IEEE, 10–15 trang nội dung chính, ít nhất 5 tài liệu tham khảo
- [ ] README đủ thành viên/MSSV, phân công, link Molab và W&B
```
