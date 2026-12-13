## Bài 4.8. Hai bài toán tự đặt (`custom_problems.py`)

### Bài tự đặt 4A (Cơ bản): Chẩn đoán y khoa nhiều bước bằng Bayes & Mô phỏng Monte Carlo
- **Đề bài**: Một căn bệnh hiếm có tỷ lệ lưu hành trong cộng đồng $P(D) = 0.01$. Xét nghiệm có độ nhạy $P(+ \mid D) = 0.99$ và độ đặc hiệu $P(- \mid \bar{D}) = 0.95$ (suy ra dương tính giả $P(+ \mid \bar{D}) = 0.05$).
  1. Tính xác suất người đó thực sự mắc bệnh nếu xét nghiệm lần 1 dương tính $P(D \mid +_1)$.
  2. Nếu người đó làm tiếp xét nghiệm lần 2 độc lập có điều kiện và vẫn dương tính, tính $P(D \mid +_1, +_2)$ bằng cập nhật Bayes tuần tự.
  3. Kiểm chứng cả hai kết quả bằng mô phỏng Monte Carlo trên $N = 200,000$ cá thể.
- **Đáp án giải tích**: $P(D \mid +_1) = \frac{1}{6} \approx 0.166667$; $P(D \mid +_1, +_2) = \frac{0.009801}{0.012276} = \frac{396}{496} = \frac{99}{124} \approx 0.798387$.

### Bài tự đặt 4B (Ứng dụng ML): Bộ phân loại Categorical Naive Bayes có làm trơn Laplace
- **Đề bài**: Cài đặt từ đầu bộ phân loại `CategoricalNaiveBayes(alpha=1.0)` cho dữ liệu đặc trưng phân loại rời rạc $\mathbf{x} = (x_1, \dots, x_d)$:
  $$\hat{P}(Y = c) = \frac{N_c + \alpha}{N + \alpha C} \quad (\text{hoặc } \frac{N_c}{N}), \qquad \hat{P}(X_j = v \mid Y = c) = \frac{N_{c, j, v} + \alpha}{N_c + \alpha K_j}$$
  Dự đoán nhãn bằng $\arg\max_c \left[\ln \hat{P}(Y=c) + \sum_{j=1}^d \ln \hat{P}(X_j = x_j \mid Y=c)\right]$ và tính xác suất hậu nghiệm chuẩn hóa bằng thủ thuật `log-sum-exp`.
- **Dữ liệu cụ thể & Oracle đối chiếu**: Tập dữ liệu phân loại quyết định hoạt động ngoài trời 14 mẫu kinh điển (4 đặc trưng categorical mã hóa số nguyên `0..K_j-1`) kèm một mẫu kiểm thử chứa giá trị hiếm để kiểm chứng tác dụng chống xác suất `0` của làm trơn Laplace $\alpha = 1.0$; đối chiếu sai số `< 1e-12` với `sklearn.naive_bayes.CategoricalNB`.
