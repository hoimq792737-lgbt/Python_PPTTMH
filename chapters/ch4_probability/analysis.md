# Phản tư & Câu hỏi Phản biện Chương 4 (`REFLECTION.md`)

Thực hiện **Bước 9 (Phản tư)** trong Khung quy trình tham chiếu và trả lời đầy đủ **3 Câu hỏi phản biện bắt buộc** của Chương 4.

---

## Phần I. Trả lời Câu hỏi Phản biện Chương 4

### Câu 1: AI có nhầm $P(A \mid B)$ với $P(B \mid A)$ không?
- **Bản chất toán học (Prosecutor's Fallacy / Base-Rate Neglect)**:
  Hai đại lượng này hoàn toàn khác nhau và liên hệ qua tỷ số xác suất tiên nghiệm (base rate):
  $$P(A \mid B) = P(B \mid A) \cdot \frac{P(A)}{P(B)}$$
  Chúng chỉ bằng nhau khi $P(A) = P(B)$ (hoặc $P(A \cap B) = 0$).
- **Khi nào AI (và con người) dễ mắc lỗi này?**
  Khi đề bài diễn đạt bằng ngôn ngữ tự nhiên mơ hồ (ví dụ: *"xét nghiệm có độ chính xác 99%, hỏi người có kết quả dương tính mắc bệnh với xác suất bao nhiêu?"*). Nếu prompt thiếu ngữ cảnh hoặc không yêu cầu viết rõ không gian biến cố, các mô hình ngôn ngữ đôi khi đọc lướt "độ nhạy $P(+ \mid \text{Bệnh}) = 0.99$" thành "xác suất mắc bệnh khi dương tính $P(\text{Bệnh} \mid +) = 0.99$".
- **Minh chứng trực tiếp từ Bài tự đặt 4A (`src/custom_problems.py`)**:
  Với tỷ lệ bệnh hiếm $P(D) = 1\%$, độ nhạy $P(+ \mid D) = 99\%$ và dương tính giả $P(+ \mid \bar{D}) = 5\%$:
  - $P(+ \mid D) = 0.99$ ($99\%$), **nhưng** $P(D \mid +) = \frac{0.01 \times 0.99}{0.01 \times 0.99 + 0.99 \times 0.05} = \frac{1}{6} \approx 16.67\%$!
  - Nguyên nhân: Số người khỏe mạnh ($99\%$) lớn gấp $99$ lần số người bệnh ($1\%$), nên $5\%$ dương tính giả trên nhóm khỏe ($0.0495$) vẫn gấp $5$ lần số ca dương tính thật ($0.0099$). Phải xét nghiệm dương tính lần 2 độc lập thì xác suất hậu nghiệm mới tăng lên $99/124 \approx 79.84\%$.

---

### Câu 2: Hiệp phương sai bằng 0 ($\text{Cov}(X, Y) = 0$) có suy ra độc lập không? Ví dụ ngược lại?
- **Trả lời**: **KHÔNG.**
  - Chiều thuận luôn đúng: $X, Y$ độc lập $\implies E[XY] = E[X]E[Y] \implies \text{Cov}(X, Y) = 0$.
  - Chiều ngược lại **sai** trong trường hợp tổng quát (trừ ngoại lệ đặc biệt như khi $(X, Y)$ đồng thời tuân theo **phân phối chuẩn hai chiều** — bivariate normal — hoặc phân phối Bernoulli hai giá trị). Lý do là $\text{Cov}(X, Y)$ chỉ đo **mối liên hệ tuyến tính** bậc nhất giữa $X$ và $Y$, hoàn toàn mù trước sự phụ thuộc phi tuyến đối xứng!
- **Phản ví dụ tường minh (đã kiểm chứng bằng unit test `test_zero_covariance_does_not_imply_independence`)**:
  Cho $X$ nhận đều 3 giá trị $\{-1, 0, 1\}$ với xác suất $P(X = -1) = P(X = 0) = P(X = 1) = \frac{1}{3}$, và đặt $Y = X^2 \in \{0, 1\}$.
  1. **Tính hiệp phương sai**:
     - $E[X] = (-1)\frac{1}{3} + 0\frac{1}{3} + 1\frac{1}{3} = 0$.
     - $XY = X^3 = X$ trên tập $\{-1, 0, 1\} \implies E[XY] = E[X^3] = (-1)\frac{1}{3} + 0 + 1\frac{1}{3} = 0$.
     - Do đó: $\text{Cov}(X, Y) = E[XY] - E[X]E[Y] = 0 - 0 \cdot \frac{2}{3} = 0$.
  2. **Chứng minh $X, Y$ phụ thuộc hoàn toàn**:
     Biết $X$ xác định tất định $Y = X^2$. Cụ thể tại $(X=0, Y=0)$:
     $$P(X = 0, Y = 0) = P(X = 0) = \frac{1}{3} \ne P(X = 0)\cdot P(Y = 0) = \frac{1}{3} \cdot \frac{1}{3} = \frac{1}{9}$$
     Vậy $\text{Cov}(X, Y) = 0$ nhưng $X$ và $Y$ **không độc lập**! (Một phản ví dụ liên tục tương tự: $X \sim \mathcal{N}(0, 1)$ và $Y = X^2$ có $E[XY] = E[X^3] = 0 = E[X]E[Y]$ nhưng $Y$ phụ thuộc hàm số vào $X$).

---

### Câu 3: Cận Chebyshev chặt đến mức nào so với xác suất thực?
- **Bản chất & Kết luận**:
  Bất đẳng thức Chebyshev $P(|X - \mu| \ge k\sigma) \le \frac{1}{k^2}$ là cận **phổ quát (distribution-free)** — đúng cho *mọi* phân phối có phương sai hữu hạn. Chính vì không khai thác thông tin hình dáng đuôi phân phối (như đuôi mũ hay đuôi chuẩn), cận này **thường khá lỏng (conservative)** đối với các phân phối thông dụng như Chuẩn, Đều hay Mũ, nhưng lại **chặt tuyệt đối (không thể cải thiện thêm trong trường hợp tổng quát)** vì tồn tại phân phối rời rạc đạt dấu bằng!
- **Bảng đối chiếu định lượng $P(|X - \mu| \ge k\sigma)$**:

| Ngưỡng lệch $k\sigma$ | Cận trên Chebyshev ($1/k^2$) | Xác suất thực $\mathcal{N}(\mu, \sigma^2)$ | Xác suất thực $\text{Uniform}(a, b)$ | Xác suất thực $\text{Exp}(\lambda)$ |
|---|---|---|---|---|
| $k = 1.5$ | **$0.4444$** ($44.4\%$) | $0.1336$ ($13.4\%$) | $0.1340$ ($13.4\%$) | $0.0821$ ($8.2\%$) |
| $k = 2.0$ | **$0.2500$** ($25.0\%$) | $0.0455$ ($4.55\%$) | **$0.0000$** (vì $|X-\mu| \le \sqrt{3}\sigma \approx 1.732\sigma$) | $0.0498$ ($5.0\%$) |
| $k = 3.0$ | **$0.1111$** ($11.1\%$) | $0.0027$ ($0.27\%$ — lỏng gấp **41 lần**) | $0.0000$ | $0.0183$ ($1.83\%$) |
| $k = 4.0$ | **$0.0625$** ($6.25\%$) | $0.000063$ (lỏng gấp **~987 lần**) | $0.0000$ | $0.0067$ ($0.67\%$) |

- **Vì sao không thể làm chặt hơn $1/k^2$ cho mọi phân phối?**
  Xét biến ngẫu nhiên 3 điểm đối xứng: $P(X = -k) = P(X = k) = \frac{1}{2k^2}$ và $P(X = 0) = 1 - \frac{1}{k^2}$ ($k \ge 1$). Khi đó $\mu = 0$, $\sigma^2 = k^2 \cdot \frac{1}{k^2} = 1$, và $P(|X - 0| \ge k\cdot 1) = \frac{1}{k^2}$ — **đạt dấu bằng tuyệt đối**! Nếu biết thêm biến ngẫu nhiên bị chặn hoặc có hàm sinh moment (sub-Gaussian), ta dùng **cận Chernoff / Hoeffding** sẽ giảm theo hàm mũ $e^{-c k^2}$ chặt hơn rất nhiều ở đuôi xa.

---

## Phần II. Phản tư Quá trình Làm việc với AI (Bước 9)

1. **AI dễ sai ở đâu nếu không kiểm soát bằng đặc tả & oracle?**
   - Dễ dùng hàm thư viện tắt (`math.comb`, `scipy.special.erf`, `np.random.multivariate_normal`, `np.linalg.cholesky`) nếu prompt không rào chắn tường minh.
   - Dễ viết công thức xác suất ở dạng nhân trực tiếp (`p**k * (1-p)**(n-k)` hoặc tích likelihood trong Naive Bayes) gây tràn dưới/tràn trên khi $n$ hoặc số chiều $d$ lớn.
   - Trong `CategoricalNaiveBayes`, nếu không quy định rõ `min_categories`, mô hình sẽ gán nhầm số lượng phạm trù $K_j$ khi tập test xuất hiện nhãn đặc trưng mới chưa có trong tập train.
2. **Prompt nào hiệu quả / không hiệu quả?**
   - *Không hiệu quả*: "Hãy code hết bài tập Chương 4 cho tôi" $\rightarrow$ mã dài, gom chung một file, thiếu kiểm tra biên và khó kiểm chứng từng công thức.
   - *Hiệu quả*: Tách rõ từng module theo quy trình **Đặc tả $\rightarrow$ Giải tay Oracle $\rightarrow$ Ràng buộc cấm thư viện tắt $\rightarrow$ Kiểm thử đối chiếu `scipy`/`sympy`/`sklearn`**.
3. **Bài học rút ra**:
   - Luôn chuyển phép tính tổ hợp và hợp lý sang **không gian log (`log-gamma`, `log-sum-exp`)**.
   - Kết hợp cả kiểm thử điểm (point-wise hand solutions) lẫn kiểm thử tính chất bất biến ($\sum p_i = 1$, $E[E[Y\mid X]] = E[Y]$, tốc độ hội tụ $O(1/\sqrt{N})$) giúp phát hiện lỗi tinh vi ngay lập tức.

---

# Báo cáo Kiểm chứng (`TEST_REPORT.md`) & Nhật ký Gỡ lỗi (`DEBUG_LOG`) — Chương 4

Thực hiện **Bước 6 (Kiểm chứng)** và **Bước 7 (Gỡ lỗi và lặp)** theo Khung quy trình tham chiếu.

---

## Phần I. Báo cáo Kiểm chứng (`pytest`)

- **Lệnh thực thi**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest ch4_probability/tests/test_ch4_probability.py -v
  ```
- **Kết quả tổng hợp**: **13 / 13 bài kiểm thử PASSED (100%)** trong `3.82s`.

| STT | Tên hàm kiểm thử | Nội dung & Oracle đối chiếu | Sai số thực tế | Kết quả |
|---|---|---|---|---|
| 1 | `test_combinatorics_hand_and_sympy_oracles` | $P_n, A_n^k, C_n^k$, tính đối xứng $\binom{n}{k}=\binom{n}{n-k}$, đối chiếu `sympy.binomial` tới $n=120$ | Chính xác tuyệt đối (`0`) | PASS |
| 2 | `test_log_gamma_and_large_combinations_no_overflow` | Lanczos `log_gamma` vs `scipy.special.gammaln`; $\ln\binom{2000}{1000}$ không tràn số | $< 10^{-13}$ | PASS |
| 3 | `test_binomial_and_hypergeometric_probs` | Đối chiếu `scipy.stats.binom.pmf`, `hypergeom.pmf`, biên $p \in \{0, 1\}$, tổng xác suất $= 1$ | $< 10^{-13}$ | PASS |
| 4 | `test_combinatorics_invalid_inputs` | Bắt lỗi số âm, kiểu `bool`, xác suất ngoài $[0, 1]$, $K > N$ | Ném đúng `ValueError`/`TypeError` | PASS |
| 5 | `test_bayes_exact_and_monte_carlo_convergence` | Bài 3 nhà máy giải tay, kiểm chứng tốc độ giảm sai số $\sim 1/\sqrt{N}$, biên $P(B)=0$ | Lý thuyết `< 1e-14`, MC tỉ lệ hội tụ $\approx 10\times$ khi $N \times 100$ | PASS |
| 6 | `test_five_distributions_against_scipy` | `erf_approx` và PMF/PDF/CDF của Nhị thức, Poisson, Chuẩn, Đều, Mũ đối chiếu `scipy.stats` | $< 10^{-13}$ | PASS |
| 7 | `test_inverse_transform_samplers_ks_test` | Kiểm định Kolmogorov–Smirnov (`scipy.stats.kstest`) cho bộ sinh mẫu Đều và Mũ biến đổi ngược | $p\text{-value} > 0.05$, hội tụ EX, DX | PASS |
| 8 | `test_discrete_rv_summary_and_risk` | EX, DX, MedX, đa mốt ModX, so sánh rủi ro hai dự án cùng kỳ vọng + bất đẳng thức Jensen | Chính xác tuyệt đối | PASS |
| 9 | `test_inequalities_lln_and_clt` | Cận Markov, Chebyshev luôn bọc trên tần suất thực nghiệm; hội tụ LLN và CLT $\mathcal{N}(\mu, \sigma^2/n)$ | Khớp lý thuyết | PASS |
| 10 | `test_bivariate_discrete_and_portfolio_optimization` | Bảng 2D giải tay, $E[E[Y\mid X]] = E[Y]$, đối chiếu `sympy.solve` cho $s^* = 53/81$ | $< 10^{-14}$ | PASS |
| 11 | `test_zero_covariance_does_not_imply_independence` | Phản ví dụ $X \in \{-1, 0, 1\}, Y = X^2 \implies \text{Cov}(X,Y)=0$ nhưng `is_independent == False` | $< 10^{-15}$ | PASS |
| 12 | `test_cholesky_and_multivariate_normal` | Đối chiếu `np.linalg.cholesky`, bắt lỗi ma trận suy biến, khôi phục $\hat{\mu}, \hat{\Lambda}$ trên $60,000$ mẫu | $\|LL^\top - \Lambda\|_F < 10^{-13}$ | PASS |
| 13 | `test_custom_problems_oracles` | Bài 4A ($1/6$ và $99/124$) & Bài 4B (`CategoricalNaiveBayes` vs `sklearn.naive_bayes.CategoricalNB`) | $< 10^{-13}$ | PASS |
