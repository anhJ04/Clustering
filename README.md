# Đồ án AHC cho chuỗi thời gian

## Phạm vi

Nhóm 2 thành viên, Python 3.9+, tái hiện cốt lõi bài Radovanović et al. (2020). Bài báo dùng weighted-average linkage, bốn khoảng cách (Euclidean/Pearson/Spearman/DTW), ba chỉ số (MSE/CDI/WCBCR), hai case study (HRES và neuroscience).

**Dữ liệu:** hiện chưa có dữ liệu gốc của bài báo. ECG200 là lựa chọn cho thực nghiệm dataset mới; không được xem là tái hiện định lượng HRES/neuroscience. Xem `data/raw/DATASET_GUIDE.md`.

## Cài đặt

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Thành phần

- `src/agglomerative.py`: AHC tự cài đặt với heap và cập nhật weighted-average.
- `src/distances.py`: Euclidean, Pearson, Spearman, DTW.
- `src/metrics.py`: MSE, CDI, WCBCR.
- `src/preprocessing.py`: z-normalization.
- `src/data.py`: đọc TSV UCR.
- `experiments/`: notebook marimo khung thực nghiệm.
- `TEAM_PLAN.md`: phân công nhóm.

## Yêu cầu nộp

Tự cài thuật toán phân cụm chính; notebook marimo riêng cho từng thí nghiệm; tái hiện ít nhất 2 thực nghiệm quan trọng; có ablation và dataset mới; ít nhất 3 metric phù hợp; so sánh và giải thích sai lệch; báo cáo IEEE 10–15 trang nội dung chính; ít nhất 5 tài liệu tham khảo; README có thành viên/MSSV, phân công, hướng dẫn, link Molab và W&B.
