# Nhật ký Prompt AI — Chương 4: Tổ hợp và Xác suất (`PROMPTS.md`)

## Khai báo công cụ AI & Môi trường (Quy định chung - Mục 2)
- **Công cụ AI hỗ trợ**: Google Antigravity Agent — Mô hình Gemini 4 Carbon (High)
- **Vai trò của AI**: Gia sư hướng dẫn công thức, hỗ trợ sinh mã từng module nhỏ theo đặc tả của người học, hỗ trợ thiết kế bộ kiểm thử đối chiếu (`pytest`).
- **Ngôn ngữ & Phiên bản**: Python 3.14.7 (`numpy 2.5.3`, `scipy 1.18.1`, `matplotlib 3.11.1`, `pytest 9.2.0`, `sympy 1.14.0`, `scikit-learn 1.9.1`).
- **Cam kết liêm chính học thuật**: Toàn bộ hàm lõi được cài đặt từ đầu bằng `NumPy` và toán học cơ sở; `scipy.stats`, `sympy`, `np.linalg.cholesky` và `scikit-learn` chỉ dùng làm **oracle đối chiếu** trong kiểm thử.

---

## Nhật ký thiết kế Prompt theo bước nhỏ (Bước 3 & Bước 4)

### Prompt 4.1 — Tổ hợp an toàn số học, Nhị thức & Siêu bội
> **Vai trò**: Trợ giảng Toán cho Khoa học Máy tính.  
> **Ngữ cảnh**: Cần cài đặt module `src/combinatorics.py` cho Chương 4.  
> **Ràng buộc kỹ thuật**:
> - Chỉ dùng Python chuẩn và `math`/`numpy` cơ bản; **không** gọi `math.factorial`, `math.comb`, `math.lgamma` hay `scipy.special` trong phần cài đặt chính.
> - Tự cài xấp xỉ Lanczos ($g=7, n=9$) cho `log_gamma(z)` để tính tổ hợp ở không gian log với $n$ lớn tới $10^6$ không tràn số `OverflowError`.
> - Cài thêm công thức truy hồi tỉ số cho `combination(n, k, use_log=False)` trả về số nguyên chính xác.
> - Dùng `combination(..., use_log=True)` để cài `binomial_prob` và `hypergeometric_prob`, xử lý đầy đủ biên $p=0, p=1$ và $k$ ngoài miền xác định.
> - Đầy đủ type hints và docstring giải thích công thức toán.

### Prompt 4.2 — Công thức xác suất đầy đủ, Bayes & Mô phỏng Monte Carlo
> **Vai trò**: Trợ giảng Xác suất Thống kê.  
> **Ngữ cảnh**: Viết module `src/bayes.py` cài đặt công thức xác suất đầy đủ và công thức Bayes cho phân hoạch $m$ biến cố $\{A_1, \dots, A_m\}$, kèm hàm mô phỏng Monte Carlo đối chiếu.  
> **Ràng buộc**:
> - Kiểm tra chặt đầu vào: `priors >= 0`, `sum(priors) == 1` (dung sai `1e-9`), `0 <= likelihoods <= 1`, ném `ValueError` nếu $P(B) = 0$.
> - Hàm Monte Carlo chỉ dùng `np.random.default_rng(seed)` để lấy mẫu phân hoạch $A$ theo xác suất cộng dồn (CDF inverse) và biến cố $B \mid A$, đồng thời có hàm khảo sát tốc độ hội tụ sai số theo $N \in \{10^2, 10^3, 10^4, 10^5\}$ so với quy luật $1/\sqrt{N}$.

### Prompt 4.3 — Tự cài PMF/PDF/CDF 5 phân phối & Bộ sinh mẫu biến đổi ngược
> **Ngữ cảnh**: Viết module `src/distributions.py` tự cài PMF/PDF và CDF cho 5 phân phối: Nhị thức, Poisson, Chuẩn, Đều, Mũ; cùng bộ sinh mẫu bằng phương pháp biến đổi ngược cho Đều $U(a,b)$ và Mũ $\text{Exp}(\lambda)$.  
> **Ràng buộc**:
> - Không dùng `scipy.stats` hay `math.erf` trong hàm cài đặt; tự cài `erf_approx(x)` bằng công thức Abramowitz & Stegun 7.1.26 (vector hóa trên mảng `np.ndarray`).
> - Các hàm nhận cả số thực đơn lẻ (`float`/`int`) và mảng NumPy 1D.
> - Bộ sinh mẫu chỉ nhận nguồn ngẫu nhiên đều $U \sim U(0, 1)$ từ `rng.random(size)` rồi áp dụng công thức $F^{-1}(U)$.

### Prompt 4.4 — Đặc trưng biến ngẫu nhiên rời rạc & Phân tích rủi ro
> **Ngữ cảnh**: Viết module `src/discrete_rv.py` nhận bảng phân phối rời rạc $(x, p)$, gộp các giá trị trùng và sắp xếp tăng dần, sau đó tính `EX`, `DX`, `ModX` (danh sách mốt), `MedX` (trung vị rời rạc đối xứng), và hàm `compare_risk(x_a, p_a, x_b, p_b)` so sánh hai phương án cùng kỳ vọng nhưng khác phương sai.

### Prompt 4.5 — Bất đẳng thức Markov, Chebyshev, Luật số lớn & Định lý giới hạn trung tâm
> **Ngữ cảnh**: Viết module `src/inequalities_limit.py` tính xác suất thực nghiệm đối chiếu cận Markov $E[X]/a$ và cận Chebyshev $\sigma^2/\varepsilon^2$; cài đặt mô phỏng Luật số lớn (quỹ đạo trung bình mẫu tích lũy) và Xấp xỉ chuẩn của trung bình mẫu $\bar{X}_n \sim \mathcal{N}(\mu, \sigma^2/n)$ trên các phân phối gốc lệch (như phân phối Mũ).

### Prompt 4.6 — Vector ngẫu nhiên 2 chiều rời rạc & Cực tiểu hóa $\text{Var}(sX + (1-s)Y)$
> **Ngữ cảnh**: Viết module `src/bivariate_discrete.py` nhận mảng giá trị `x_vals`, `y_vals` và ma trận xác suất đồng thời `joint_prob`.  
> **Đầu ra**: Phân phối biên, $E[X], E[Y], \text{Var}(X), \text{Var}(Y), \text{Cov}(X, Y), \rho_{XY}$, kỳ vọng có điều kiện $E[Y \mid X = x]$, và tỷ lệ tối ưu $s^*$ làm cực tiểu $\text{Var}(sX + (1-s)Y)$ (kèm xử lý suy biến khi $\text{Var}(X - Y) = 0$).

### Prompt 4.7 — Khai triển Cholesky (Chương 2) & Phân phối chuẩn nhiều chiều
> **Ngữ cảnh**: Viết module `src/multivariate_normal.py`.  
> **Ràng buộc**:
> - Không dùng `np.linalg.cholesky` hay `rng.multivariate_normal`.
> - Tự cài `cholesky_decomposition(cov)` kiểm tra đối xứng & xác định dương.
> - Tự cài biến đổi Box-Muller sinh $Z \sim \mathcal{N}(0, I_d)$ từ $U(0, 1)$, sau đó biến đổi $X = \mu + Z L^\top$.
> - Viết hàm ước lượng lại $\hat{\mu}$ và $\hat{\Lambda}$ (cả MLE chia $n$ và không chệch chia $n-1$) từ mẫu.

### Prompt 4.8 — Hai bài toán tự đặt (Chẩn đoán y khoa Bayes & Categorical Naive Bayes)
> **Ngữ cảnh**: Viết module `src/custom_problems.py` giải quyết 2 bài toán tự đặt có dữ liệu đầu vào cụ thể và đáp án đối chiếu:
> 1. Cập nhật Bayes nhiều bước cho xét nghiệm bệnh hiếm ($P(D)=1\%$, độ nhạy $99\%$, độ đặc hiệu $95\%$) qua 1 và 2 lần dương tính liên tiếp + đối chiếu Monte Carlo.
> 2. Lớp `CategoricalNaiveBayes(alpha=1.0)` tự cài từ đầu với làm trơn Laplace trong không gian log và chuẩn hóa `log-sum-exp` để phân loại dữ liệu categorical, đối chiếu với `sklearn.naive_bayes.CategoricalNB`.
