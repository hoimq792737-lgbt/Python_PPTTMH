# Phản tư & Câu hỏi Phản biện Chương 6 (`REFLECTION.md`)

Thực hiện **Bước 9 (Phản tư)** trong Khung quy trình tham chiếu và trả lời đầy đủ **3 Câu hỏi phản biện bắt buộc** của Chương 6.

---

## Phần I. Trả lời Câu hỏi Phản biện Chương 6

### Câu 1: Vì sao ước lượng MLE của phương sai chuẩn ($\hat{\sigma}^2_{\text{MLE}} = S^2$) lại bị chệch?
- **Giải thích trực giác hình học & thống kê**:
  Phương sai thật đo bình phương khoảng cách trung bình quanh **kỳ vọng thật $\mu$**: $\sigma^2 = E[(X_i - \mu)^2]$. Tuy nhiên trong thực tế ta không biết $\mu$ nên MLE thay bằng **trung bình mẫu $\bar{X}$** — mà $\bar{X} = \arg\min_{c \in \mathbb{R}} \sum_{i=1}^n (X_i - c)^2$ lại chính là điểm làm cực tiểu tổng bình phương độ lệch trên chính mẫu đó!
  Do đó, với mọi mẫu quan sát, dữ liệu luôn nằm gần $\bar{X}$ của chính nó hơn là nằm gần $\mu$ thật:
  $$\sum_{i=1}^n (X_i - \bar{X})^2 \le \sum_{i=1}^n (X_i - \mu)^2$$
- **Chứng minh đại số chính xác**:
  Thêm bớt $\mu$ và khai triển hằng đẳng thức:
  $$\sum_{i=1}^n (X_i - \mu)^2 = \sum_{i=1}^n \big[(X_i - \bar{X}) + (\bar{X} - \mu)\big]^2 = \sum_{i=1}^n (X_i - \bar{X})^2 + n(\bar{X} - \mu)^2$$
  (số hạng tích chéo $2(\bar{X} - \mu)\sum_{i=1}^n (X_i - \bar{X}) = 0$). Lấy kỳ vọng hai vế, với $E[(X_i - \mu)^2] = \sigma^2$ và $E[(\bar{X} - \mu)^2] = \text{Var}(\bar{X}) = \frac{\sigma^2}{n}$:
  $$n\sigma^2 = E\left[\sum_{i=1}^n (X_i - \bar{X})^2\right] + n\cdot\frac{\sigma^2}{n} \implies E\left[\sum_{i=1}^n (X_i - \bar{X})^2\right] = (n - 1)\sigma^2$$
  Chia hai vế cho $n$:
  $$E[\hat{\sigma}^2_{\text{MLE}}] = E[S^2] = \frac{n - 1}{n}\sigma^2 < \sigma^2 \quad \left(\text{độ chệch } \text{Bias}(S^2) = -\frac{\sigma^2}{n}\right)$$
  Việc ước lượng trước tham số trung bình $\bar{X}$ đã "tiêu tốn" mất **1 bậc tự do** (ràng buộc tuyến tính $\sum_{i=1}^n (X_i - \bar{X}) = 0$), khiến không gian phần dư chỉ còn $n - 1$ chiều độc lập. Phép hiệu chỉnh Bessel chia cho $n - 1$ tạo ra $S'^2$ không chệch ($E[S'^2] = \sigma^2$), dù khi $n \to \infty$ thì $\hat{\sigma}^2_{\text{MLE}}$ vẫn là ước lượng không chệch tiệm cận (asymptotically unbiased).

---

### Câu 2: MAP khác MLE ở đâu, và khi nào hai ước lượng trùng nhau ($\alpha = \beta = 1$)?
- **Sự khác biệt bản chất**:
  - **MLE (Maximum Likelihood Estimation)** coi tham số $\theta$ là hằng số chưa biết và chỉ cực đại hóa mức độ khớp với dữ liệu hiện tại:
    $$\hat{\theta}_{\text{MLE}} = \arg\max_\theta \ln p(D \mid \theta)$$
  - **MAP (Maximum A Posteriori)** coi $\theta$ là đại lượng ngẫu nhiên có phân phối tiên nghiệm $p(\theta)$ phản ánh tri thức nền trước khi thu thập dữ liệu, rồi cực đại hóa mật độ hậu nghiệm theo công thức Bayes:
    $$\hat{\theta}_{\text{MAP}} = \arg\max_\theta \big[\ln p(D \mid \theta) + \ln p(\theta)\big]$$
  - **Ý nghĩa trong Học máy**: Số hạng $\ln p(\theta)$ đóng vai trò **thành phần điều chuẩn (regularization)** chống quá khớp (overfitting) khi cỡ mẫu $n$ nhỏ! Ví dụ:
    - Tung đồng xu $n = 3$ lần đều ra Ngửa ($m = 3$): MLE kết luận cực đoan $\hat{\theta}_{\text{MLE}} = 1.0$ (xác suất Sấp bằng $0$ tuyệt đối), còn MAP với $\text{Beta}(2, 2)$ cho $\hat{\theta}_{\text{MAP}} = \frac{3+1}{3+2} = 0.80$.
    - Trong hồi quy tuyến tính: tiên nghiệm chuẩn $\beta \sim \mathcal{N}(0, \tau^2 I)$ biến MAP thành **Hồi quy Ridge** ($\ell_2$), còn tiên nghiệm Laplace biến MAP thành **Hồi quy Lasso** ($\ell_1$).
- **Khi nào MAP và MLE trùng nhau?**
  Khi phân phối tiên nghiệm là **phân phối đều (phẳng / không mang thông tin ưu tiên — uniform prior)** trên miền tham số, vì khi đó $\ln p(\theta) = \text{const}$ nên đạo hàm theo $\theta$ bằng $0$!
  Cụ thể trong mô hình Beta–Bernoulli với $\theta \sim \text{Beta}(\alpha, \beta)$:
  $$p(\theta) = \frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)} \theta^{\alpha-1}(1-\theta)^{\beta-1}$$
  Khi **$\alpha = \beta = 1$**, $p(\theta) = 1$ trên $[0, 1]$ chính là $\text{Uniform}(0, 1)$, và công thức MAP rút gọn thành:
  $$\hat{\theta}_{\text{MAP}} = \frac{m + 1 - 1}{n + 1 + 1 - 2} = \frac{m}{n} \equiv \hat{\theta}_{\text{MLE}}$$
  Ngoài ra, ở giới hạn tiệm cận **$n \to \infty$**, dữ liệu $\ln p(D \mid \theta) = O(n)$ áp đảo hoàn toàn tiên nghiệm cố định $\ln p(\theta) = O(1)$, nên $\hat{\theta}_{\text{MAP}} \to \hat{\theta}_{\text{MLE}}$ với mọi tiên nghiệm khả vi khác không tại tham số thật.

---

### Câu 3: Tiên nghiệm liên hợp (Conjugate Prior) là gì và vì sao thuận tiện?
- **Định nghĩa**:
  Cho họ hàm hợp lý $p(D \mid \theta)$. Một họ phân phối xác suất $\mathcal{P}$ được gọi là **tiên nghiệm liên hợp** đối với hàm hợp lý đó nếu khi chọn tiên nghiệm $p(\theta) \in \mathcal{P}$, phân phối hậu nghiệm $p(\theta \mid D) = \frac{p(D \mid \theta)p(\theta)}{p(D)}$ **cũng thuộc cùng họ phân phối $\mathcal{P}$** (chỉ cập nhật các siêu tham số — hyperparameters).
  *Các cặp liên hợp tiêu biểu*:
  - $\text{Beta}(\alpha, \beta)$ liên hợp với **Bernoulli / Nhị thức** $\to \text{Beta}(\alpha + m, \beta + n - m)$.
  - $\text{Dirichlet}(\boldsymbol{\alpha})$ liên hợp với **Categorical / Đa thức** $\to \text{Dirichlet}(\boldsymbol{\alpha} + \mathbf{N})$ (chính là nền tảng của làm trơn Laplace trong Naive Bayes ở Chương 4!).
  - $\text{Gamma}(\alpha, \beta)$ liên hợp với **Poisson** và **Mũ**.
  - **Chuẩn (Gaussian)** liên hợp với kỳ vọng của phân phối Chuẩn (và hồi quy tuyến tính chuẩn).
- **Vì sao đặc biệt thuận tiện?**
  1. **Tránh tích phân chuẩn hóa nhiều chiều phức tạp**: Mẫu số $p(D) = \int p(D \mid \theta)p(\theta)d\theta$ trong định lý Bayes thường không tính được giải tích (đòi hỏi MCMC hoặc Variational Inference rất tốn kém). Với tiên nghiệm liên hợp, hậu nghiệm có dạng đóng đã biết sẵn hằng số chuẩn hóa, nên ta có ngay kỳ vọng, phương sai và mốt MAP bằng vài phép cộng đại số!
  2. **Cập nhật trực tuyến / tuần tự tự nhiên (Sequential / Online Bayesian Learning)**: Hậu nghiệm của ngày hôm nay đóng vai trò y hệt dạng hàm tiên nghiệm của ngày mai — khi có thêm lô dữ liệu mới, hệ thống chỉ cần cộng dồn thống kê đủ vào siêu tham số với chi phí $O(1)$ mà không cần lưu lại hay huấn luyện lại từ đầu toàn bộ dữ liệu cũ.
  3. **Diễn giải trực giác rõ ràng dưới dạng "quan sát giả" (pseudo-counts)**: Ví dụ $\text{Beta}(\alpha, \beta)$ tương đương với việc đã nhìn thấy trước $\alpha - 1$ lần thành công và $\beta - 1$ lần thất bại.

---

## Phần II. Phản tư Quá trình Làm việc với AI (Bước 9)

1. **Những lỗi thực tế đã phát hiện nhờ Oracle & Unit Test**:
   - Lỗi thiếu hệ số $1/\sqrt{2}$ trong `std_normal_cdf` khi viết mới bộ giải phân vị ở Chương 6 đã lập tức lộ diện nhờ hai lớp kiểm chứng độc lập: đối chiếu điểm với `scipy.stats.norm.ppf` và mô phỏng độ phủ $20,000$ mẫu.
   - Lỗi bước nhảy quá lớn trong tối ưu số Cholesky cho thấy khi dùng `gradient_ascent` trên hàm log-likelihood, việc chia trung bình $\frac{1}{n}\ell(\theta)$ là kỹ thuật thiết yếu để tốc độ học `lr` không phụ thuộc cỡ mẫu $n$.
   - Việc kiểm tra trực tiếp mã nguồn `QuadraticDiscriminantAnalysis` của `scikit-learn` giúp làm sáng tỏ sự đồng nhất giữa công thức MLE thuần túy (`ddof=0`) của bài giảng và cài đặt chuẩn công nghiệp.
2. **Bài học đúc kết**:
   Không bao giờ tin mù quáng vào mã sinh tự động cho các hàm toán học đặc biệt (như phân vị hay nghịch đảo ma trận) nếu chưa kiểm thử đối xứng qua cả công thức giải tay lẫn mô phỏng Monte Carlo quy mô lớn ($\ge 10,000$ lần lặp).
