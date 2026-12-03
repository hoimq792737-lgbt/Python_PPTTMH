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
