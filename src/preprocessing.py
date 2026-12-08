"""Tiền xử lý chuỗi thời gian."""
import numpy as np
def z_normalize_rows(X,eps=1e-12):
    """Z-normalize độc lập từng chuỗi theo trục thời gian."""
    X=np.asarray(X,float); return (X-X.mean(axis=1,keepdims=True))/np.maximum(X.std(axis=1,keepdims=True),eps)
