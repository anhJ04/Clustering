"""Đọc TSV UCR: cột đầu là nhãn, các cột còn lại là điểm chuỗi."""
from pathlib import Path
import numpy as np
def load_ucr_tsv(path):
    """Trả về X (n_series,length) và y; không dùng y trong bước fit clustering."""
    rows=[]; labels=[]
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                p=line.strip().split('\t'); labels.append(p[0]); rows.append([float(v) for v in p[1:] if v])
    if len({len(r) for r in rows})!=1: raise ValueError('Các chuỗi không cùng chiều dài')
    return np.asarray(rows,float),np.asarray(labels)
