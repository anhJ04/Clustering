# Đọc hiểu và đánh giá bài báo

> A. Rodriguez, A. Laio. _Clustering by fast search and find of density peaks._ Science 344(6191), 1492–1496, 2014.

## 1. Bài toán và động cơ

Bài báo nhắm tới hạn chế của hai họ thuật toán phân cụm phổ biến:

- **Phân hoạch theo tâm** (K-means, K-medoids): gán mỗi điểm cho tâm gần nhất nên chỉ tìm được cụm có dạng cầu, và cần biết trước số cụm K.
- **Dựa trên mật độ** (DBSCAN, mean-shift): tìm được cụm có hình dạng bất kỳ. Tuy nhiên DBSCAN cần chọn ngưỡng nhiễu (khó chọn), còn mean-shift cần biểu diễn dữ liệu trong không gian vectơ và tối ưu lặp, nên tốn chi phí.

Tác giả đề xuất DPC (Density Peaks Clustering). DPC chỉ cần ma trận khoảng cách giữa các điểm, không lặp, và cho phép người dùng _nhìn_ ra tâm cụm trên một đồ thị hai chiều.

## 2. Ý tưởng và thuật toán

**Giả định cốt lõi.** Tâm cụm là điểm (i) có mật độ cục bộ cao hơn các láng giềng, và (ii) nằm tương đối xa mọi điểm có mật độ cao hơn nó.

Với mỗi điểm $i$, thuật toán tính hai đại lượng:

$$\rho_i = \sum_{j} \chi(d_{ij} - d_c), \qquad \chi(x) = \begin{cases}1 & x < 0\\ 0 & x \ge 0\end{cases} \tag{1}$$

$$\delta_i = \min_{j:\,\rho_j > \rho_i} d_{ij}, \qquad \delta_{i^*} = \max_j d_{i^*j} \text{ với } i^* \text{ là điểm có mật độ lớn nhất} \tag{2}$$

Trong đó $d_c$ là khoảng cách cắt, tham số duy nhất của thuật toán. Với dữ liệu nhỏ, tác giả thay nhân cắt $\chi$ bằng nhân Gauss/mũ $\rho_i = \sum_j \exp\!\big(-(d_{ij}/d_c)^2\big)$ để giảm sai số thống kê.

**Các bước:**

1. Tính $\rho_i$ và $\delta_i$ cho mọi điểm.
2. Vẽ **đồ thị quyết định** (decision graph) với trục $(\rho, \delta)$. Tâm cụm là các điểm có **cả $\rho$ lẫn $\delta$ lớn bất thường**, tức nằm tách ra ở góc trên bên phải. Điểm có $\delta$ lớn nhưng $\rho$ nhỏ là ngoại lai. Khi khó nhìn, có thể sắp $\gamma_i = \rho_i\delta_i$ giảm dần và chọn các điểm đứng trước "bước nhảy".
3. **Gán nhãn trong một lượt.** Duyệt các điểm theo $\rho$ giảm dần; mỗi điểm không phải tâm nhận nhãn của láng giềng gần nhất có mật độ cao hơn nó.
4. **Tách lõi và quầng (core/halo).** Với mỗi cụm, vùng biên là các điểm của cụm nằm cách một điểm thuộc cụm khác chưa tới $d_c$. Gọi $\rho_b$ là mật độ cao nhất trong vùng biên. Điểm có $\rho > \rho_b$ thuộc **lõi**, các điểm còn lại thuộc **quầng** (xem như nhiễu).

**Độ phức tạp.** Cần toàn bộ ma trận khoảng cách: bộ nhớ $O(N^2)$, thời gian $O(N^2)$ để tính $\rho$ và $\delta$.

**Quy tắc chọn $d_c$.** Chọn $d_c$ sao cho trung bình mỗi điểm có khoảng **1–2% tổng số điểm** làm láng giềng.

## 3. Các thực nghiệm trong bài

| Thực nghiệm | Dữ liệu                                                             | Kết quả bài báo nêu                                                                                                                                         |
| ----------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hình 1      | 28 điểm 2D                                                          | Minh họa đồ thị quyết định: 2 tâm, 3 ngoại lai                                                                                                              |
| Hình 2B–E   | 4000 và 1000 điểm sinh từ 5 đỉnh mật độ chồng lấn, cộng 20% nền đều | Thấy rõ 5 tâm trên đồ thị quyết định; quầng khớp với vùng nhiễu                                                                                             |
| Hình 2F     | Mẫu con từ 10.000 điểm                                              | Tỉ lệ điểm gán khác so với phân cụm tham chiếu < 1%, kể cả khi chỉ còn 1000 điểm                                                                            |
| Hình 3      | 4 bộ chuẩn: Aggregation, S-set (15 cụm), FLAME, Spiral              | Kết quả tương đương phương pháp gốc của từng bộ; K-means (bổ sung S3–S4) cho kết quả kém hơn                                                                |
| Bổ sung     | 16 cụm trong 256 chiều; bộ Seeds (210 mẫu, 3 lớp)                   | Tìm đúng số cụm; 97% điểm lõi được phân loại đúng                                                                                                           |
| Hình 4      | Olivetti Faces, dùng độ tương đồng ảnh CW-SSIM, $d_c = 0{,}07$      | 100 ảnh đầu, 9 tâm: nhận ra 7/10 người. Đủ 400 ảnh: khoảng 30 người được nhận ra; $r_{true} \approx 68\%$, $r_{false} \approx 1{,}2\%$ với khoảng 42–50 tâm |
| Bổ sung     | Quỹ đạo động lực học phân tử                                        | 8 cụm khớp với 8 bồn động học                                                                                                                               |

## 4. Đánh giá phản biện

### 4.1. Điểm mạnh

1. **Đơn giản và minh bạch.** Chỉ có hai công thức và một lượt gán nhãn. Khác với K-means hay EM, DPC không tối ưu lặp nên không phụ thuộc khởi tạo ngẫu nhiên: cùng đầu vào luôn cho cùng kết quả.
2. **Chỉ cần ma trận khoảng cách.** Áp dụng được cho dữ liệu không có biểu diễn vectơ tự nhiên, như ảnh khuôn mặt với độ đo CW-SSIM ở Hình 4.
3. **Tìm được cụm không lồi**, ví dụ Spiral ở Hình 3D, do việc gán đi theo chuỗi láng giềng có mật độ cao hơn chứ không theo khoảng cách tới tâm.
4. **Đồ thị quyết định là một công cụ trực quan.** Nó giúp người phân tích thấy được cấu trúc dữ liệu, đồng thời phát hiện ngoại lai (điểm có $\delta$ lớn, $\rho$ nhỏ).
5. **Có khái niệm lõi/quầng** để đánh dấu điểm không chắc chắn, mà không phải loại bỏ điểm bằng một ngưỡng nhiễu cứng như DBSCAN.

### 4.2. Hạn chế và giả định ngầm

1. **Chọn tâm vẫn là bước thủ công.** Bài mô tả số cụm "nảy sinh một cách trực quan", nhưng thực chất là con người khoanh tâm trên đồ thị. Chính tác giả thừa nhận với Olivetti "số tâm không rõ ràng" và phải dựa vào đồ thị $\gamma$. Gợi ý dùng luật lũy thừa của $\gamma$ để chọn tâm tự động chỉ dừng ở mức đề xuất. Như vậy, nhận định "không cần biết trước số cụm" chỉ đúng khi đồ thị quyết định có các điểm tách biệt rõ.
2. **Nhạy với $d_c$ và với lựa chọn nhân.** Quy tắc 1–2% là kinh nghiệm, không có lý giải lý thuyết, và bài không nói giá trị $d_c$ cụ thể cho Hình 2 và Hình 3. Bài khẳng định kết quả bền khi thay đổi $d_c$ (Hình S1) nhưng chỉ kiểm tra trên dữ liệu Hình 2. Với Olivetti, giá trị $d_c = 0{,}07$ được đưa ra mà không giải thích cách chọn.
3. **Một mức $d_c$ chung cho toàn bộ dữ liệu.** Khi các cụm có mật độ chênh lệch lớn, cụm thưa nằm cạnh cụm dày có thể có $\rho$ và $\delta$ đều nhỏ. Tâm của cụm thưa khi đó không nổi lên trên đồ thị, và cụm bị gộp vào cụm dày.
4. **Giả định mỗi cụm có đúng một đỉnh mật độ.** Một cụm dài, phẳng hoặc có nhiều đỉnh mật độ có thể bị tách thành nhiều cụm. Ngược lại, hai cụm nối với nhau bằng một dải có mật độ cao có thể bị gộp.
5. **Lỗi gán lan truyền theo chuỗi (hiệu ứng domino).** Mỗi điểm lấy nhãn của "cha" có mật độ cao hơn. Nếu một điểm ở vùng giáp ranh bị gán sai, toàn bộ các điểm phía sau trong chuỗi đều sai theo. Việc gán trong một lượt vừa là ưu điểm về tốc độ, vừa không có cơ chế sửa sai.
6. **Mơ hồ khi mật độ bằng nhau.** Với nhân cắt, $\rho$ là số nguyên nên các điểm trùng mật độ rất thường gặp. Công thức (2) dùng $\rho_j > \rho_i$ chặt, nên với hai điểm có cùng mật độ cực đại, $\delta$ không xác định rõ. Bài không nêu cách phá thế hòa, trong khi kết quả phụ thuộc vào lựa chọn này. Bản cài đặt của nhóm sắp xếp ổn định theo chỉ số.
7. **Chi phí $O(N^2)$.** Ma trận khoảng cách đầy đủ giới hạn DPC ở dữ liệu cỡ vài chục nghìn điểm. Bài báo không bàn về khả năng mở rộng.
8. **"Không phụ thuộc số chiều" cần hiểu đúng.** DPC không cần tọa độ, nhưng ước lượng mật độ bằng đếm láng giềng vẫn chịu ảnh hưởng của hiện tượng tập trung khoảng cách khi số chiều cao. Ví dụ 256 chiều trong bài là dữ liệu tổng hợp với các cụm tách biệt rõ, nên chưa đủ để khái quát.

### 4.3. Vấn đề về đánh giá thực nghiệm và khả năng tái hiện

1. **Đánh giá chủ yếu định tính.** Hình 2 và Hình 3 so sánh bằng mắt. Hình 2F đo độ _nhất quán_ so với phân cụm tham chiếu do chính DPC tạo ra, không đo độ _chính xác_ so với nhãn thật. Bài không dùng các độ đo chuẩn như ARI hay NMI.
2. **So sánh với phương pháp khác còn mỏng.** Chỉ so với K-means trong phần bổ sung, và K-means là đối thủ yếu trên dữ liệu không lồi. Không có so sánh định lượng với DBSCAN, mean-shift hay phân cụm phổ, dù phần mở đầu đặt DPC trong bối cảnh các phương pháp này.
3. **Quầng không được kiểm chứng.** Bài nói quầng khớp với vùng nhiễu nhưng không đo tỉ lệ điểm nhiễu thật bị đưa vào quầng.
4. **Thiếu chi tiết để tái hiện:** giá trị $d_c$ của từng thí nghiệm; cách tính "trung bình 1–2% láng giềng" (theo phân vị khoảng cách hay theo số láng giềng trung bình); cách phá thế hòa; cách chọn tâm cụ thể ở Hình 3. Olivetti còn có luật gán riêng (không gán nếu khoảng cách tới cha lớn hơn $d_c$), khác với thuật toán ở phần chính.

### 4.4. Đối chiếu với kết quả của nhóm

Kết quả thực nghiệm của nhóm minh họa cụ thể cho một số điểm ở trên:

- **Độ nhạy với nhân và $d_c$ (4.2.2).** Trên Wine, cùng $d_c$ và cùng 3 tâm, nhân cắt đạt ARI 0,847 và NMI 0,835, còn nhân Gauss chỉ đạt ARI 0,499 và NMI 0,579. Trên Olivetti, tăng `neighbor_percent` từ 1% lên 3% làm tỉ lệ điểm lõi (nhân cắt) giảm từ 32,5% xuống 7,5%. Với nhân Gauss ở mức 2–3%, toàn bộ 400 ảnh rơi vào quầng. Như vậy, nhận định "bền với $d_c$" không còn đúng khi chuyển từ dữ liệu 2D của Hình 2 sang dữ liệu thật.
- **Chọn tâm (4.2.1).** Mọi thí nghiệm của nhóm đều cố định số tâm bằng số cụm đã biết (5 cho Hình 2, 40 cho Olivetti, 3 cho Wine), tức là dùng thông tin mà DPC lẽ ra phải tự tìm ra. Đây là lựa chọn để so sánh được, và cần nêu rõ là một sai khác so với quy trình chọn tâm bằng mắt của bài.
- **Quầng (4.3.3).** Tỉ lệ quầng biến động rất mạnh: 1058/4000 ở Hình 2B, 0/1000 ở Hình 2C, 354/400 ở Olivetti với nhân cắt 2%. Điều này cho thấy quầng phụ thuộc mạnh vào $d_c$ và mật độ mẫu, nên khó dùng làm nhãn "nhiễu" một cách tin cậy.
- **Thiếu chi tiết tái hiện (4.3.4).** Thí nghiệm Olivetti của nhóm dùng $d_c$ theo phân vị (≈ 0,197) thay cho $d_c = 0{,}07$, dùng 40 tâm thay cho 9 tâm trên 100 ảnh, và không áp luật "không gán". Vì vậy kết quả chưa so sánh trực tiếp được với $r_{true}$ và $r_{false}$ trong bài.

## 5. Hướng cải tiến trong các nghiên cứu sau

Các hạn chế trên đã thúc đẩy nhiều biến thể của DPC:

- **Ước lượng mật độ theo k láng giềng gần nhất thay cho $d_c$ toàn cục**, giúp thích nghi với cụm có mật độ khác nhau. Ví dụ DPC-KNN [2].
- **Gán nhãn hai bước hoặc theo trọng số mờ** để hạn chế hiệu ứng domino. Ví dụ FKNN-DPC [3].
- **Dùng láng giềng chung (shared nearest neighbors)** cho cả mật độ lẫn bước gán. Ví dụ SNN-DPC [4].
- **Chọn tâm tự động** dựa trên phân phối của $\gamma$, chẳng hạn phát hiện điểm gãy hoặc ngoại lai trên đường $\gamma$ đã sắp xếp. Hướng này chính tác giả đã gợi ý.

## 6. Kết luận

DPC đóng góp một ý tưởng đơn giản và có sức gợi mở: mô tả tâm cụm bằng hai đại lượng $\rho$ và $\delta$, rồi biến việc chọn số cụm thành một bài toán trực quan trên đồ thị quyết định. Tuy nhiên, các nhận định "tự động", "bền với $d_c$" và "phát hiện nhiễu" chủ yếu được minh họa bằng hình ảnh trên dữ liệu thuận lợi, thiếu đánh giá định lượng và so sánh đầy đủ. Kết quả của nhóm cho thấy trên dữ liệu thật, lựa chọn $d_c$, nhân mật độ và số tâm ảnh hưởng đáng kể đến kết quả. Đây là các yếu tố cần được nêu rõ khi áp dụng DPC.

## Tài liệu tham khảo

[1] A. Rodriguez and A. Laio, "Clustering by fast search and find of density peaks," _Science_, vol. 344, no. 6191, pp. 1492–1496, 2014.

[2] M. Du, S. Ding, and H. Jia, "Study on density peaks clustering based on k-nearest neighbors and principal component analysis," _Knowledge-Based Systems_, vol. 99, pp. 135–145, 2016.

[3] J. Xie, H. Gao, W. Xie, X. Liu, and P. W. Grant, "Robust clustering by detecting density peaks and assigning points based on fuzzy weighted K-nearest neighbors," _Information Sciences_, vol. 354, pp. 19–40, 2016.

[4] R. Liu, H. Wang, and X. Yu, "Shared-nearest-neighbor-based clustering by fast search and find of density peaks," _Information Sciences_, vol. 450, pp. 200–226, 2018.

[5] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise," in _Proc. KDD_, 1996, pp. 226–231.

[6] D. Comaniciu and P. Meer, "Mean shift: A robust approach toward feature space analysis," _IEEE Trans. Pattern Anal. Mach. Intell._, vol. 24, no. 5, pp. 603–619, 2002.
