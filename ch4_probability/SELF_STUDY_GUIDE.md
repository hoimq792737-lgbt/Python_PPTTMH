# Hướng dẫn Tự học Chương 4 — Khung Tóm lược & Câu hỏi Tự đặt (`SELF_STUDY_GUIDE.md`)

> **Lưu ý quan trọng từ Gia sư AI (Tuân thủ Liêm chính học thuật)**:
> Đề bài yêu cầu: *"Chương này sinh viên tự học. Nộp 1–2 trang bản tóm lược viết bằng lời của chính mình (không chép nguyên văn từ AI) và 3–5 câu hỏi tự đặt kèm câu trả lời. AI chỉ đóng vai gia sư."*
> Tài liệu dưới đây đóng vai trò **sơ đồ kiến thức & gợi ý sườn bài của gia sư**. Khi nộp bản tóm lược 1–2 trang, bạn hãy **đọc hiểu ý chính rồi tự diễn đạt lại bằng văn phong, ví dụ thực tế của riêng bạn** (không sao chép nguyên văn).

---

## Phần A. Khung sườn gợi ý cho Bản tóm lược 1–2 trang (để bạn tự viết lại bằng lời của mình)

### 1. Từ bài toán đếm đến các định nghĩa xác suất
- **Ba quy tắc đếm cốt lõi**: Hoán vị $P_n = n!$ (sắp thứ tự toàn bộ $n$ phần tử); Chỉnh hợp $A_n^k = \frac{n!}{(n-k)!}$ (chọn $k$ phần tử **có** thứ tự); Tổ hợp $C_n^k = \binom{n}{k}$ (chọn $k$ phần tử **không** phân biệt thứ tự). *Góc nhìn lập trình*: Khi $n$ lớn, ta tính trong không gian log $\ln(n!) = \ln\Gamma(n+1)$ để tránh tràn số.
- **Ba cách nhìn xác suất**:
  1. *Cổ điển*: tỷ số số kết cục thuận lợi chia tổng số kết cục đồng khả năng.
  2. *Hình học*: tỷ số độ đo (độ dài, diện tích, thể tích) trên miền liên tục.
  3. *Thống kê (tần suất)*: khi lặp phép thử $N$ lần độc lập, tần suất $m/N$ hội tụ về xác suất thật khi $N \to \infty$ (nền tảng của mô phỏng Monte Carlo).

### 2. Xác suất có điều kiện, Công thức đầy đủ & Tư duy Bayes
- $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ phản ánh việc **thu hẹp không gian mẫu** về biến cố $B$ đã xảy ra, kéo theo công thức nhân $P(A \cap B) = P(A)P(B \mid A)$.
- Khi không gian mẫu được chia thành các nguyên nhân xung khắc $\{A_1, \dots, A_m\}$:
  - **Xác suất đầy đủ** đi theo chiều *thuận* (từ nguyên nhân suy ra hệ quả): $P(B) = \sum_i P(A_i)P(B \mid A_i)$.
  - **Công thức Bayes** đi theo chiều *ngược* (quan sát hệ quả $B$, cập nhật lại niềm tin về nguyên nhân $A_k$): $\text{Hậu nghiệm} \propto \text{Tiên nghiệm} \times \text{Hợp lý}$.

### 3. Đại lượng ngẫu nhiên, Đặc trưng số & Hệ thống các phân phối quan trọng
- **Mô tả đầy đủ**: Biến rời rạc dùng bảng xác suất / PMF $p(x)$; biến liên tục dùng hàm mật độ PDF $f(x)$; cả hai thống nhất qua hàm phân phối tích lũy CDF $F(x) = P(X \le x)$.
- **Các con số tóm tắt**: Kỳ vọng $E[X]$ (tâm trọng lực), trung vị $\text{Med}(X)$ (điểm chia đôi xác suất, bền vững trước ngoại lai), mốt $\text{Mod}(X)$ (giá trị dễ gặp nhất), và phương sai $\text{Var}(X) = E[(X - E[X])^2]$ (độ phân tán / mức độ rủi ro).
- **Bản đồ các phân phối**:
  - *Đếm rời rạc*: Bernoulli / Nhị thức (lấy mẫu có hoàn lại), Siêu bội (lấy mẫu không hoàn lại), Categorical (nhiều nhánh rời rạc), Poisson (số sự kiện hiếm trong một khoảng thời gian).
  - *Liên tục nền tảng & Thống kê suy diễn*: Đều $U(a,b)$ (nguồn sinh số ngẫu nhiên qua biến đổi ngược $F^{-1}(U)$), Mũ $\text{Exp}(\lambda)$ (thời gian chờ không nhớ), Chuẩn $\mathcal{N}(\mu, \sigma^2)$ (trọng tâm của CLT), các phân phối thống kê $\chi^2, \text{Student-}t$ (dùng ước lượng phương sai và trung bình ở Chương 6), cùng $\text{Beta}, \text{Dirichlet}$ (tiên nghiệm liên hợp cho xác suất ở Chương 6).

### 4. Các bất đẳng thức xác suất, Định lý giới hạn & Vector ngẫu nhiên nhiều chiều
- **Bất đẳng thức chặn đuôi**: Markov ($P(X \ge a) \le E[X]/a$ cho $X \ge 0$), Chebyshev ($P(|X-\mu|\ge\varepsilon) \le \sigma^2/\varepsilon^2$), Chernoff (chặn hàm mũ chặt hơn nhờ hàm sinh moment), và Jensen ($E[\varphi(X)] \ge \varphi(E[X])$ với $\varphi$ lồi — giải thích vì sao nhà đầu tư ngại rủi ro thích phương sai nhỏ và chứng minh tính không âm của phân kỳ KL).
- **Hai trụ cột hội tụ**: Luật số lớn bảo đảm $\bar{X}_n \xrightarrow{P} \mu$; Định lý giới hạn trung tâm giải thích vì sao phân phối của $\bar{X}_n$ tiến về hình chuông $\mathcal{N}(\mu, \sigma^2/n)$ bất kể phân phối gốc lệch ra sao.
- **Vector ngẫu nhiên & Chuẩn nhiều chiều**: Ma trận hiệp phương sai $\Lambda$ và hệ số tương quan $\rho \in [-1, 1]$ đo sự biến thiên tuyến tính cùng chiều hay ngược chiều (nhờ $\text{Cov}(X, Y) < 0$, ta có thể đa dạng hóa danh mục $sX + (1-s)Y$ để giảm rủi ro). Với $\mathcal{N}_d(\mu, \Lambda)$, khai triển Cholesky $\Lambda = LL^\top$ biến vector chuẩn tắc độc lập $Z$ thành vector tương quan $X = \mu + LZ$.

---

## Phần B. 5 Câu hỏi Tự đặt kèm Gợi ý Trả lời (Tham khảo để bạn tự chọn / biến tấu)

### Câu hỏi 1: Khi nào phân phối Siêu bội $\text{Hypergeom}(N, K, n)$ có thể xấp xỉ tốt bằng phân phối Nhị thức $B(n, p = K/N)$, và trực giác đằng sau là gì?
- **Gợi ý trả lời**: Khi cỡ tổng thể $N$ rất lớn so với cỡ mẫu lấy ra $n$ (thường theo quy tắc thực hành $n / N < 0.05$). Khi đó, việc rút không hoàn lại vài phần tử gần như không làm thay đổi tỷ lệ thành phần $K/N$ của lô hàng còn lại, nên các lần rút trở nên xấp xỉ độc lập như rút có hoàn lại trong lược đồ Bernoulli. Phương sai Siêu bội bằng $np(1-p)\frac{N-n}{N-1}$, trong đó hệ số hiệu chỉnh hữu hạn $\frac{N-n}{N-1} \to 1$ khi $N \to \infty$.

### Câu hỏi 2: Tại sao phương pháp biến đổi ngược $X = F^{-1}(U)$ giúp sinh được mẫu từ phân phối Mũ rất nhanh, nhưng lại khó áp dụng trực tiếp cho phân phối Chuẩn?
- **Gợi ý trả lời**: Phân phối Mũ có CDF dạng đóng sơ cấp $F(x) = 1 - e^{-\lambda x}$ nên giải phương trình $F(x) = u$ ra ngay $F^{-1}(u) = -\frac{1}{\lambda}\ln(1-u)$ chỉ bằng một phép logarit. Ngược lại, CDF của phân phối Chuẩn chứa tích phân $\Phi(x) = \frac{1}{\sqrt{2\pi}}\int_{-\infty}^x e^{-t^2/2}dt$ không biểu diễn được bằng hàm sơ cấp hữu hạn; muốn đảo ngược trực tiếp phải xấp xỉ số hàm `erfinv`. Vì vậy, khi tự cài đặt cho phân phối Chuẩn, phép biến đổi tọa độ cực **Box–Muller** trên cặp $(U_1, U_2)$ thuận tiện và chính xác hơn.

### Câu hỏi 3: Giữa Kỳ vọng $E[X]$ và Trung vị $\text{Med}(X)$, đặc trưng nào phản ánh tốt hơn thu nhập điển hình của người dân trong một khu vực có vài tỷ phú? Vì sao?
- **Gợi ý trả lời**: **Trung vị ($\text{Med}(X)$)** phản ánh tốt hơn. Kỳ vọng $E[X] = \sum x_i p_i$ tuyến tính theo giá trị độ lớn $x_i$, nên chỉ cần một tỷ phú có thu nhập gấp $10,000$ lần mức phổ biến cũng kéo $E[X]$ vọt lên cao (phân phối lệch phải mạnh), khiến đa số người dân đều có thu nhập thấp hơn mức "trung bình". Ngược lại, trung vị chỉ phụ thuộc vào thứ tự tích lũy xác suất đạt mốc $50\%$, nên hầu như không bị dịch chuyển bởi các giá trị ngoại lai ở đuôi xa.

### Câu hỏi 4: Trong bài toán ghép danh mục $Z(s) = sX + (1-s)Y$, vì sao hai tài sản có tương quan âm ($\rho_{XY} < 0$) lại giúp giảm rủi ro mạnh hơn hai tài sản tương quan dương?
- **Gợi ý trả lời**: Vì $\text{Var}(sX + (1-s)Y) = s^2\text{Var}(X) + (1-s)^2\text{Var}(Y) + 2s(1-s)\rho_{XY}\sigma_X\sigma_Y$. Với $s \in (0, 1)$, số hạng thứ ba mang dấu của $\rho_{XY}$: khi $\rho_{XY} < 0$, lúc tài sản $X$ sụt giảm thì $Y$ có xu hướng tăng lên để bù đắp, làm số hạng hiệp phương sai âm triệt tiêu bớt phương sai riêng lẻ. Thậm chí nếu $\rho_{XY} = -1$, chọn $s^* = \frac{\sigma_Y}{\sigma_X + \sigma_Y}$ giúp đưa phương sai danh mục về đúng bằng $0$ (rủi ro bằng $0$).

### Câu hỏi 5: Giả định "ngây thơ" (Naive) trong bộ phân loại Naive Bayes nằm ở đâu, và vì sao dù giả định đó thường bị vi phạm trong thực tế, thuật toán vẫn phân loại hiệu quả?
- **Gợi ý trả lời**: Giả định nằm ở việc xem các đặc trưng $X_1, \dots, X_d$ **độc lập có điều kiện với nhau khi đã biết nhãn lớp $Y = c$**: $P(X_1, \dots, X_d \mid Y=c) = \prod_{j=1}^d P(X_j \mid Y=c)$, giúp giảm số tham số cần ước lượng từ cấp số mũ $O(K^d)$ xuống tuyến tính $O(d \cdot K)$. Trong thực tế (như từ vựng email hay thời tiết "Nóng" đi kèm "Nắng"), các đặc trưng có tương quan nên xác suất hậu nghiệm tính ra thường bị đẩy quá sát $0$ hoặc $1$; tuy nhiên **thứ tự xếp hạng $\arg\max_c P(Y=c \mid \mathbf{x})$** (ranh giới quyết định phân loại) vẫn thường đúng ngay cả khi xác suất tuyệt đối bị lệch!
