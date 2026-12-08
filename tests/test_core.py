import unittest
import numpy as np
from src.distances import euclidean,pearson_distance,spearman_distance,dtw_distance
from src.agglomerative import AgglomerativeClustering
class TestCore(unittest.TestCase):
 def test_euclidean(self): self.assertAlmostEqual(euclidean([0,0],[3,4]),5)
 def test_symmetric(self):
  for f in [euclidean,pearson_distance,spearman_distance,dtw_distance]: self.assertAlmostEqual(f([1,2,3],[3,2,1]),f([3,2,1],[1,2,3]))
 def test_two_groups(self):
  X=np.array([[0.,0.],[.1,0.],[10.,10.],[10.1,10.]])
  m=AgglomerativeClustering(2).fit(X)
  self.assertEqual(len(set(m.labels_)),2); self.assertEqual(m.labels_[0],m.labels_[1]); self.assertNotEqual(m.labels_[0],m.labels_[2])
 def test_average_matches_scipy(self):
  from scipy.cluster.hierarchy import linkage
  from scipy.spatial.distance import pdist
  X=np.array([[0.],[1.],[4.],[10.]])
  a=AgglomerativeClustering(1).fit(X).linkage_matrix_; b=linkage(pdist(X),method='average')
  np.testing.assert_allclose(a[:,2],b[:,2])
if __name__=='__main__': unittest.main()
