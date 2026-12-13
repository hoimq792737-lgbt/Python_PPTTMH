# Đọc – Hiểu – Giải thích Mã nguồn Chương 4 (`CODE_EXPLANATION.md`)

Tài liệu thực hiện **Bước 5 (Đọc – hiểu – giải thích)** của Khung quy trình tham chiếu: giải thích bản chất từng thuật toán, từng bước xử lý số học và ánh xạ trực tiếp sang công thức toán học.

---

## 1. `src/combinatorics.py` — Đếm an toàn số học không tràn số
- **Vì sao không tính trực tiếp $n! / (k!(n-k)!)$ bằng `float`?**
  Với $n = 2000$, $2000! \approx 3.31 \times 10^{5735}$ vượt xa ngưỡng tối đa của `float64` ($\approx 1.797 \times 10^{308}$), gây `OverflowError`.
- **Giải pháp 1 — Truy hồi tỉ số nguyên (`use_log=False`)**:
  $$\binom{n}{k} = \prod_{i=1}^{m} \frac{n - m + i}{i}, \quad m = \min(k, n - k)$$
  Trong dòng `result = (result * (n_int - m + i)) // i`, tích của $i$ số nguyên liên tiếp luôn chia hết cho $i!$, nên tại mỗi bước lặp $i$, phép chia nguyên `// i` luôn chia hết không dư, giữ kích thước trung gian nhỏ nhất có thể.
- **Giải pháp 2 — Xấp xỉ Lanczos cho $\ln\Gamma(z)$ (`use_log=True`)**:
  Dùng công thức Lanczos ($g=7, 9$ hệ số) tính trực tiếp $\ln\Gamma(n+1) = \ln(n!)$ với độ phức tạp $O(1)$ và độ chính xác $\sim 10^{-15}$. Khi tính `binomial_prob` và `hypergeometric_prob`, toàn bộ phép nhân chia tổ hợp được chuyển thành phép cộng trừ trong miền log rồi mới lấy `math.exp(...)` ở bước cuối cùng (vì xác suất luôn thuộc $[0, 1]$ nên kết quả cuối không bao giờ tràn số!).

## 2. `src/bayes.py` — Công thức Bayes & Tốc độ hội tụ Monte Carlo
- Dòng `joint = p * lik` tính đồng thời $P(A_i \cap B) = P(A_i) P(B \mid A_i)$ cho mọi $i=1\dots m$.
- Tổng `p_b = np.sum(joint)` chính là công thức xác suất đầy đủ $P(B) = \sum_{i=1}^m P(A_i)P(B \mid A_i)$, và `joint / p_b` cho vector hậu nghiệm $P(A_k \mid B)$.
- Trong `simulate_bayes_monte_carlo`:
  - `sampled_a = np.searchsorted(np.cumsum(p), u_a, side="right")` thực hiện lấy mẫu rời rạc bằng **biến đổi ngược trên hàm bậc thang CDF**: khoảng $[F_{k-1}, F_k)$ có độ dài đúng bằng $P(A_k)$.
  - `a_given_b = sampled_a[event_b]` lọc đúng tập con các kịch bản có $B$ xảy ra, phản ánh trực tiếp định nghĩa xác suất có điều kiện theo tần suất thống kê!
  - Theo Định lý giới hạn trung tâm cho tần suất mẫu, sai số chuẩn của ước lượng tỷ lệ giảm theo $\sqrt{p(1-p)/N} = O(1/\sqrt{N})$.

## 3. `src/distributions.py` — Hàm lỗi `erf_approx` & Biến đổi ngược
- **Hàm lỗi `erf_approx(z)`**:
  - Với $|z| \le 3.5$: chuỗi Maclaurin $\text{erf}(z) = \frac{2}{\sqrt{\pi}}\sum_{m=0}^\infty \frac{(-1)^m z^{2m+1}}{m!(2m+1)}$ hội tụ siêu nhanh về sai số máy $10^{-15}$ sau 50 số hạng.
  - Với $|z| > 3.5$: chuỗi đan dấu dễ bị khử số có nghĩa (catastrophic cancellation), nên ta chuyển sang phân số liên tục Legendre tính hàm lỗi bù $\text{erfc}(|z|)$ rồi suy ra $\text{erf}(z) = \text{sign}(z)(1 - \text{erfc}(|z|))$.
- **Phương pháp biến đổi ngược (Inverse Transform Sampling)**:
  Nếu $U \sim U(0, 1)$ và $F$ liên tục tăng ngặt thì $X = F^{-1}(U)$ có hàm phân phối $P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x)$.
  - Đều $U(a, b)$: $F(x) = \frac{x-a}{b-a} = u \implies x = a + (b-a)u$.
  - Mũ $\text{Exp}(\lambda)$: $F(x) = 1 - e^{-\lambda x} = u \implies x = -\frac{1}{\lambda}\ln(1 - u)$. Vì `rng.random()` sinh $u \in [0, 1)$, ta giữ nguyên `1.0 - u` thuộc $(0, 1]$ thay vì viết `ln(u)` (tránh lỗi $\ln(0)$ khi $u = 0.0$).

## 4. `src/discrete_rv.py` & `src/bivariate_discrete.py`
- **Gộp bảng rời rạc**: dùng `np.unique(..., return_inverse=True)` và `np.add.at` để gộp xác suất nếu người dùng truyền trùng giá trị $x$ và chuẩn hóa thứ tự $x_1 < x_2 < \dots < x_m$ trước khi tìm trung vị $\text{Med}(X)$.
- **Tối ưu danh mục $Z(s) = sX + (1-s)Y$**:
  Khai triển song tuyến tính của phương sai:
  $$g(s) = \text{Var}(sX + (1-s)Y) = s^2 \text{Var}(X-Y) - 2s(\text{Var}(Y) - \text{Cov}(X, Y)) + \text{Var}(Y)$$
  Cho $g'(s) = 0$ thu được nghiệm duy nhất $s^* = \frac{\text{Var}(Y) - \text{Cov}(X, Y)}{\text{Var}(X) + \text{Var}(Y) - 2\text{Cov}(X, Y)}$ khi $\text{Var}(X-Y) > 0$.

## 5. `src/multivariate_normal.py` — Cholesky & Box-Muller
- **Khai triển Cholesky $\Lambda = L L^\top$**: So sánh phần tử cột theo cột từ trái sang phải:
  - Trên đường chéo ($i = j$): $\Lambda_{ii} = \sum_{k=0}^{i-1} L_{ik}^2 + L_{ii}^2 \implies L_{ii} = \sqrt{\Lambda_{ii} - \sum_{k=0}^{i-1} L_{ik}^2}$. Nếu biểu thức dưới căn $\le 0$, ma trận không xác định dương.
  - Dưới đường chéo ($i > j$): $L_{ij} = \frac{1}{L_{jj}}(\Lambda_{ij} - \sum_{k=0}^{j-1} L_{ik}L_{jk})$.
- **Vì sao $X = \mu + L Z$ có phân phối $\mathcal{N}(\mu, \Lambda)$?**
  Với $Z \sim \mathcal{N}(0, I_d)$ (sinh bởi phép biến đổi tọa độ cực Box-Muller), $E[X] = \mu + L E[Z] = \mu$, và $\text{Cov}(X) = L \text{Cov}(Z) L^\top = L I_d L^\top = \Lambda$. Trong code với ma trận mẫu dạng hàng $Z \in \mathbb{R}^{n \times d}$, phép nhân tương ứng là `mu[None, :] + Z @ L.T`.

## 6. `src/custom_problems.py` — Categorical Naive Bayes trong miền Log
- Nếu nhân trực tiếp $\prod_{j=1}^d P(X_j = x_j \mid Y = c)$ khi nhiều đặc trưng, tích các số nhỏ sẽ bị làm tròn thành `0.0` (underflow) hoặc nếu một đặc trưng chưa gặp trong tập huấn luyện ($N_{c,j,v} = 0$) toàn bộ tích bị triệt tiêu về `0`.
- **Làm trơn Laplace** cộng $\alpha$ vào tử số và $\alpha K_j$ vào mẫu số (đảm bảo $\sum_{v=0}^{K_j - 1} \frac{N_{c,j,v} + \alpha}{N_c + \alpha K_j} = \frac{N_c + \alpha K_j}{N_c + \alpha K_j} = 1$).
- **Thủ thuật `log-sum-exp`**: để tính $\ln \sum_c e^{\ell_c}$ không tràn số, ta đặt $m = \max_c \ell_c$ rồi tính $m + \ln \sum_c e^{\ell_c - m}$ (số mũ lớn nhất bằng $0$, nên $e^{\ell_c - m} \in (0, 1]$ luôn an toàn tuyệt đối).
