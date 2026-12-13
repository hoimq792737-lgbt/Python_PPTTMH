# Phân tích – Chương 2: Không gian Vector, Ánh xạ Tuyến tính & Chéo hóa

*(Mọi số liệu dưới đây được ghi nhận từ lần chạy thật trên Python 3.12.16, NumPy 2.5.5, SciPy, scikit-learn 1.9.1, Matplotlib 3.11.2, pytest 9.2.0.)*

---

## 1. Cơ sở toán học & Chứng minh mẫu bổ sung

1. **Khử Gauss–Jordan & Dạng bậc thang rút gọn (RREF)** kết nối 4 bài toán cốt lõi:
   - Phân tích hệ vector (`analyze_vector_system`): số cột pivot bằng hạng và số chiều $\dim(\operatorname{Span}(V))$; các cột tương ứng của $V$ tạo thành cơ sở.
   - Đổi cơ sở (`change_of_basis_matrix`): biến đổi sơ cấp $(B^* \mid S^*) \to (I \mid P_{B \to S})$ cho trực tiếp $P_{B \to S} = (B^*)^{-1} S^*$.
   - Ánh xạ tuyến tính (`im_and_ker_basis`): các cột pivot của $A$ sinh $\operatorname{Im} f$, các biến tự do của $\operatorname{RREF}(A)$ sinh $\operatorname{Ker} f$, bảo đảm định lý hạng – số khuyết $\dim(\operatorname{Im} f) + \dim(\operatorname{Ker} f) = n$.
   - Không gian riêng (`eigenspace_basis`): $N_\lambda = \operatorname{Ker}(A - \lambda I)$.
2. **Chứng minh giải tích Đề mẫu 3 ($f: \mathbb{R}^3 \to \mathbb{R}^4$, $f(x, y, z) = (2x, x+y, x-y, x+z)$ là ánh xạ tuyến tính):**
   - Lấy bất kỳ $u = (x_1, y_1, z_1), v = (x_2, y_2, z_2) \in \mathbb{R}^3$ và $\alpha, \beta \in \mathbb{R}$:
     $$f(\alpha u + \beta v) = \big(2(\alpha x_1 + \beta x_2),\ (\alpha x_1+\beta x_2)+(\alpha y_1+\beta y_2),\ (\alpha x_1+\beta x_2)-(\alpha y_1+\beta y_2),\ (\alpha x_1+\beta x_2)+(\alpha z_1+\beta z_2)\big)$$
     $$= \alpha(2x_1, x_1+y_1, x_1-y_1, x_1+z_1) + \beta(2x_2, x_2+y_2, x_2-y_2, x_2+z_2) = \alpha f(u) + \beta f(v).$$
   - Suy ra $f$ tuyến tính, có ma trận chính tắc $A = \begin{bmatrix}2 & 0 & 0\\ 1 & 1 & 0\\ 1 & -1 & 0\\ 1 & 0 & 1\end{bmatrix}$ ($\operatorname{rank}(A) = 3 \implies \dim\operatorname{Im} f = 3,\ \dim\operatorname{Ker} f = 0$). Đã kiểm chứng thêm bằng `verify_linearity` ($\text{max\_err} < 10^{-12}$).
3. **Tính xác định dương (Sylvester & Cholesky) trên ma trận 2×2 và 3×3:**
   - Ma trận 2×2 xác định dương $\begin{bmatrix}2 & 1\\ 1 & 3\end{bmatrix}$: $\Delta_1 = 2 > 0,\ \Delta_2 = 5 > 0 \implies$ xác định dương, Cholesky tồn tại duy nhất.
   - Ma trận 2×2 bán xác định dương $\begin{bmatrix}1 & 2\\ 2 & 4\end{bmatrix}$ ($\Delta_2 = 0$) và bất định $\begin{bmatrix}1 & 2\\ 2 & 1\end{bmatrix}$ ($\Delta_2 = -3 < 0$) đều không xác định dương chặt.
   - Ma trận 3×3 xác định dương $\begin{bmatrix}4 & 2 & -2\\ 2 & 10 & 2\\ -2 & 2 & 5\end{bmatrix}$ ($\Delta_1=4, \Delta_2=36, \Delta_3=108 > 0$) so với mẫu 3×3 không xác định dương $\begin{bmatrix}2 & 1 & 3\\ 1 & 2 & 3\\ 3 & 3 & 1\end{bmatrix}$ ($\Delta_3 = -15 < 0$).

---

## 2. Kết quả kiểm thử thực tế (`pytest` — 16/16 PASSED)

Lệnh chạy: `pytest -v chapters/ch2_vector_spaces/tests/test_ch2_vector_spaces.py` → **16 / 16 PASSED** trong `5.54s`:

| Nhóm kiểm thử | Oracle đối chiếu độc lập | Kết quả |
|---|---|---|
| Hệ vector, hạng, trích cơ sở (`test_vector_system_rank_and_basis`) | `np.linalg.matrix_rank` | PASS (`rank = 3`, ĐLTT = `False`) |
| Chuẩn $\ell_2, \ell_3, \ell_\infty$, Frobenius (`test_norms_vs_numpy`) | `np.linalg.norm` | PASS |
| Đổi cơ sở & kiểm chiều $P(B \to S)$ vs $P(S \to B)$ (2 tests) | `np.linalg.inv(B) @ S`, $B[u]_B = S[u]_S$ | PASS (`[u]_B = [6, -4, 5]`) |
| Gram–Schmidt (CGS, MGS trên $H_8$, `verify_same_span`) (2 tests) | `np.linalg.qr`, $Q^T Q = I$ | PASS |
| Ánh xạ tuyến tính, kiểm tuyến tính, `Im`/`Ker`, $P^{-1}AP$ (2 tests) | `verify_linearity`, `null_space`, `inv(P)@A@P` | PASS ($\dim\operatorname{Im}+\dim\operatorname{Ker}=3$) |
| Đa thức đặc trưng, $N_\lambda$, Jacobi & $B^4$ (`test_char_poly_...`) | `np.poly`, `np.linalg.eigh`, `matrix_power` | PASS ($\sum\lambda_i = \operatorname{tr}B$, $\prod\lambda_i=\det B$) |
| Sylvester 2×2, 3×3 & Cholesky thực/phức + kiểm đối xứng (2 tests) | `np.linalg.cholesky` (thực & phức), tính tay | PASS (`< 1e-8`) |
| PCA từ đầu (`test_pca_vs_sklearn`) | `sklearn.decomposition.PCA` | PASS (`< 1e-6`) |
| Bài tự đặt $T(p)=p'+2p$ trên $P_2[x]$ (`test_custom_basic_p2x`) | Đáp án tính tay (`-λ³+6λ²-12λ+8`) | PASS |
| Trường hợp biên, vẽ đồ thị $\ell_p$ & Hệ thống giải (3 tests) | `ValueError`, file PNG, `matrix_power` | PASS |

---

## 3. Trả lời trực tiếp 3 Câu hỏi Phản biện Chương 2 (Đề bài Mục 4)

### Câu 1: Gram–Schmidt cổ điển (CGS) mất tính trực giao khi nào, nhận biết bằng cách nào?
- **Khi nào mất tính trực giao?**  
  Trong CGS, ta trừ toàn bộ hình chiếu từ vector gốc $v_j$: $u_j' = v_j - \sum_{i<j}\langle v_j, u_i\rangle u_i$. Khi hệ vector đầu vào **gần phụ thuộc tuyến tính** — tức **số điều kiện $\kappa(V) = \operatorname{cond}(V)$ lớn** — hai số hạng $v_j$ và tổng hình chiếu $\sum_{i<j}\langle v_j, u_i\rangle u_i$ gần bằng nhau, gây **triệt tiêu chữ số có nghĩa (catastrophic cancellation)**. Sai số làm tròn nhỏ $\sim \varepsilon_{\text{mach}}\kappa(V)$ bị khuếch đại khi chia cho $\|u'_j\|_2$ rất nhỏ, làm $u_j$ mang lại thành phần song song với các $u_i$ trước đó. Sai số trực giao của CGS tăng cỡ $O(\varepsilon_{\text{mach}}\kappa(V)^2)$, trong khi Modified Gram–Schmidt (MGS) chỉ tăng cỡ $O(\varepsilon_{\text{mach}}\kappa(V))$ và Householder QR giữ ổn định cỡ $O(\varepsilon_{\text{mach}})$.
- **Nhận biết bằng cách nào?**  
  Tính trực tiếp **chỉ số sai số trực chuẩn** $\|Q^T Q - I\|_F$ (hoặc $\max_{i \ne j}|\langle q_i, q_j\rangle|$) sau khi trực chuẩn hóa — nếu lớn hơn nhiều so với $n \cdot \varepsilon_{\text{mach}} \approx 10^{-14}$ là đã mất trực giao.
- **Minh chứng thực nghiệm thật trên ma trận Hilbert $H_n$ ($H_{ij} = \frac{1}{i+j+1}$)** chạy trực tiếp từ `src/Cthuc.py`:

| Cỡ ma trận $H_n$ | Số điều kiện $\kappa_2(H_n)$ | Sai số CGS $\|Q^TQ-I\|_F$ | Sai số MGS $\|Q^TQ-I\|_F$ | Sai số `np.linalg.qr` (Householder) |
|---|---|---|---|---|
| $n = 4$ | $1.55 \times 10^4$ | $5.13 \times 10^{-11}$ | $4.05 \times 10^{-13}$ | $6.91 \times 10^{-16}$ |
| $n = 6$ | $1.50 \times 10^7$ | $7.13 \times 10^{-5}$ | $2.72 \times 10^{-10}$ | $8.39 \times 10^{-16}$ |
| $n = 8$ | $1.53 \times 10^{10}$ | **$1.44 \times 10^{0}$ (mất hoàn toàn!)** | $7.64 \times 10^{-7}$ | $8.64 \times 10^{-16}$ |
| $n = 10$ | $\approx 1.60 \times 10^{13}$ | *Dừng do $\|u'_9\|_2 < 10^{-10}$* | *Dừng do $\|u'_9\|_2 < 10^{-10}$* | $\approx 10^{-15}$ |

### Câu 2: Vì sao ma trận đối xứng thực luôn chéo hóa trực giao được?
Định lý Phổ (Spectral Theorem) bảo đảm mọi ma trận đối xứng thực $A \in \mathbb{R}^{n\times n}$ ($A^T = A$) đều viết được dưới dạng $A = P D P^T$ với $P^T P = I$ và $D$ đường chéo thực, nhờ 3 tính chất cốt lõi:
1. **Mọi trị riêng đều là số thực:** Nếu $Av = \lambda v$ ($v \in \mathbb{C}^n \setminus \{0\}$) thì $\lambda \|v\|_2^2 = v^H A v = (v^H A^T v)^H = (v^H A v)^H = \bar{\lambda}\|v\|_2^2 \implies \lambda = \bar{\lambda} \in \mathbb{R}$ (nên tồn tại vector riêng thực $v_1 \in \mathbb{R}^n$, $\|v_1\|_2 = 1$).
2. **Các vector riêng ứng với trị riêng phân biệt luôn trực giao:** Nếu $Av_1 = \lambda_1 v_1$, $Av_2 = \lambda_2 v_2$ với $\lambda_1 \ne \lambda_2$ thì $\lambda_1 \langle v_1, v_2\rangle = \langle Av_1, v_2\rangle = \langle v_1, A^T v_2\rangle = \langle v_1, Av_2\rangle = \lambda_2 \langle v_1, v_2\rangle \implies \langle v_1, v_2\rangle = 0$.
3. **Không gian bù trực giao $W = v_1^\perp$ là bất biến dưới $A$:** Với mọi $w \in W$ ($\langle w, v_1\rangle = 0$), ta có $\langle Aw, v_1\rangle = \langle w, A^T v_1\rangle = \langle w, Av_1\rangle = \lambda_1 \langle w, v_1\rangle = 0 \implies Aw \in W$. Do đó quy nạp theo số chiều $n$ luôn tìm đủ $n$ vector riêng đơn vị đôi một trực giao (kể cả khi có trị riêng bội như $B$ với $\lambda = 5$ bội 2), lập thành ma trận trực giao $P$. Đây cũng là lý do ma trận hiệp phương sai $\Sigma = \frac{1}{n-1}X_c^T X_c$ trong PCA luôn chéo hóa trực giao được và có mọi trị riêng $\lambda_i \ge 0$.

### Câu 3: AI có nhầm $P(B \to S)$ với $P(S \to B)$ không?
- **Có — đây là một trong những lỗi kinh điển dễ gặp nhất khi vibe coding đại số tuyến tính**, vì các giáo trình khác nhau dùng hai cách gọi ngược nhau cho ký hiệu "ma trận chuyển từ $B$ sang $S$":
  - **Quy ước giáo trình học phần:** Cột của $P(B \to S)$ là tọa độ các vector cơ sở $S$ biểu diễn theo $B$, tức $P(B \to S) = (B^*)^{-1} S^*$, thỏa công thức đổi tọa độ ngược chiều $[u]_B = P(B \to S)[u]_S$ và tính trực tiếp qua $(B^* \mid S^*) \to (I \mid P)$.
  - **Lỗi AI hay mắc:** Nếu prompt không khóa chặt công thức $(B^* \mid S^*) \to (I \mid P)$ và $[u]_B = P[u]_S$, AI thường mặc định trả về $(S^*)^{-1} B^*$ (thực chất là $P(S \to B) = P(B \to S)^{-1}$) hoặc xếp vector cơ sở theo hàng thay vì cột (ra chuyển vị).
- **Cách khóa lỗi trong mã & test Chương 2:**
  - Ghi tường minh công thức `P(B -> S) = (B*)^(-1) S*` và quy ước xếp cột ngay trong `spec.md` và docstring `change_of_basis_matrix`.
  - Viết unit test bất biến hình học `test_change_of_basis_direction_not_swapped`: không chỉ so với `np.linalg.inv(B) @ S` mà còn kiểm tra **bất biến vector trong cơ sở chính tắc** $B \cdot [u]_B = S \cdot [u]_S$ và xác nhận $P(B \to S) \cdot P(S \to B) = I$ (với $P(B \to S) \ne P(S \to B)$).
