"""MSE, CDI, WCBCR theo công thức bài báo; metric là hàm khoảng cách."""
import numpy as np
def _groups(X,labels):
    labels=np.asarray(labels); return [X[labels==v] for v in np.unique(labels)]
def _centers(groups): return [g.mean(axis=0) for g in groups]
def mse_index(X,labels,metric):
    """Trung bình d(x, centroid)^2 trên mọi đối tượng."""
    groups=_groups(np.asarray(X,float),labels)
    vals=[metric(x,g.mean(axis=0))**2 for g in groups for x in g]
    return float(np.mean(vals))
def cdi_index(X,labels,metric):
    """CDI; within term theo Eq. (5)-(7), denominator là trung bình d giữa centroid."""
    groups=_groups(np.asarray(X,float),labels); centers=_centers(groups); k=len(groups)
    if k<2:return float('nan')
    within=[]
    for g in groups:
        n=len(g); within.append(sum(metric(x,y)**2 for x in g for y in g)/(2*n*n))
    between=[metric(centers[i],centers[j]) for i in range(k) for j in range(i+1,k)]
    den=float(np.mean(between))
    return float(np.sqrt(np.mean(within))/den) if den>0 else float('inf')
def wcbcr_index(X,labels,metric):
    """Tổng bình phương nội cụm chia tổng bình phương giữa các centroid."""
    groups=_groups(np.asarray(X,float),labels); centers=_centers(groups)
    num=sum(metric(x,c)**2 for g,c in zip(groups,centers) for x in g)
    den=sum(metric(centers[i],centers[j])**2 for i in range(len(centers)) for j in range(i+1,len(centers)))
    return float(num/den) if den>0 else float('inf')
