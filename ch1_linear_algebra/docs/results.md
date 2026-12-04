# Kết quả thực tế – Chương 1

Mọi nội dung dưới đây được sinh từ lần chạy thật trong môi trường: Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39, Python 3.13.18, NumPy 2.5.3.
Tái tạo: xem mục "Cách chạy" trong `README.md`. Số đo thời gian thay đổi theo máy; các kết quả số học khác là tất định (seed cố định).

## 1. Kiểm thử tự động

Lệnh: `python -m pytest -v` → dòng cuối: `============================= 263 passed in 0.44s ==============================`. Chi tiết từng test: `docs/outputs/pytest_verbose.txt`.

| File test | Số test |
|---|---:|
| test_matrix_operations.py | 55 |
| test_matrix_types.py | 28 |
| test_determinant.py | 59 |
| test_rank.py | 40 |
| test_inverse.py | 69 |
| test_applications.py | 12 |
| **Tổng** | **263** |

Kiểm thử đột biến (thực hiện thủ công trên bản sao): chèn 5 lỗi riêng lẻ vào `ch1.py` (bỏ đếm đổi hàng trong `det_gauss`; bỏ đổi dấu trong Laplace; bỏ dấu (−1)^(i+j) của phần bù đại số; quên chuyển vị trong `adjugate`; làm hỏng `is_row_echelon`) → cả 5 lần `pytest` đều báo ít nhất 1 test thất bại.

## 2. So sánh thời gian hai phương pháp định thức

Máy đo: Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39, Python 3.13.18, NumPy 2.5.3.
Thời gian = trung vị của nhiều lần đo, ma trận ngẫu nhiên chuẩn tắc (seed = 0).

| n | Laplace (s) | Gauss (s) | Laplace / Gauss | sai số tương đối Gauss so với NumPy |
|---:|---:|---:|---:|---:|
| 2 | 4.478e-06 | 7.778e-06 | 0.6× | 2.8e-16 |
| 3 | 7.267e-06 | 5.902e-06 | 1.2× | 1.6e-16 |
| 4 | 1.673e-05 | 6.903e-06 | 2.4× | 0.0e+00 |
| 5 | 6.635e-05 | 8.930e-06 | 7.4× | 1.8e-16 |
| 6 | 4.013e-04 | 1.137e-05 | 35.3× | 5.7e-16 |
| 7 | 3.184e-03 | 1.503e-05 | 211.7× | 5.8e-16 |
| 8 | 2.438e-02 | 1.782e-05 | 1367.7× | 2.8e-15 |
| 9 | 1.893e-01 | 2.195e-05 | 8625.7× | 2.0e-16 |
| 15 | — | 7.128e-05 | — | 9.6e-16 |
| 20 | — | 1.481e-04 | — | 1.7e-15 |
| 30 | — | 4.189e-04 | — | 4.2e-15 |
| 50 | — | 1.782e-03 | — | 4.0e-15 |
| 75 | — | 5.876e-03 | — | 4.3e-14 |
| 100 | — | 1.344e-02 | — | 8.3e-14 |
| 150 | — | 5.387e-02 | — | 8.1e-14 |
| 200 | — | 1.040e-01 | — | 2.1e-13 |

![Biểu đồ thời gian](benchmark_determinant.png)

Dữ liệu thô: `docs/benchmark_determinant.csv`. Nhận xét: tỉ lệ Laplace/Gauss tăng từ 0,6× (n=2) lên ≈ 8 626× (n=9) – đúng xu hướng O(n!) so với O(n³).

## 3. Các bài mẫu từ bài giảng (Bài 1–5)

```text
========================================================================
Bài 1: Khả nghịch và ma trận nghịch đảo
========================================================================
A =
 [[ 1.  2. -1.]
 [ 1.  2.  1.]
 [ 2.  3.  0.]]
det(A): Laplace = 2.000000 | Gauss = 2.000000 | NumPy = 2.000000
Tính tay (khai triển hàng 1): 1·(0−3) − 2·(0−2) + (−1)·(3−4) = −3 + 4 + 1 = 2 ≠ 0 ⇒ A khả nghịch.
Ma trận phần bù đại số C =
 [[-3.  2. -1.]
 [-3.  2.  1.]
 [ 4. -2.  0.]]
Ma trận phụ hợp adj(A) = Cᵀ =
 [[-3. -3.  4.]
 [ 2.  2. -2.]
 [-1.  1.  0.]]
A⁻¹ (Gauss–Jordan) =
 [[-1.5 -1.5  2.0]
 [ 1.0  1.0 -1.0]
 [-0.5  0.5  0.0]]
A⁻¹ (adj/det)      =
 [[-1.5 -1.5  2.0]
 [ 1.0  1.0 -1.0]
 [-0.5  0.5  0.0]]
A⁻¹ (NumPy, đối chiếu) =
 [[-1.5 -1.5  2.0]
 [ 1.0  1.0 -1.0]
 [-0.5  0.5  0.0]]
max|A·A⁻¹ − I| = 0.00e+00;  |GJ − NumPy|max = 0.00e+00

========================================================================
Bài 2: Hạng của ma trận 3×5
========================================================================
A =
 [[ 0.  2.  1. -1.  3.]
 [ 1.  2.  0.  0.  1.]
 [ 1.  4.  1. -1.  4.]]
  Bước 1: Đổi chỗ hàng 1 ↔ hàng 2 (chọn pivot cột 1)
  Bước 2: h3 ← h3 − (1)·h1
  Bước 3: h3 ← h3 − (1)·h2
Dạng bậc thang A* =
 [[ 1.  2.  0.  0.  1.]
 [ 0.  2.  1. -1.  3.]
 [ 0.  0.  0.  0.  0.]]
Cột pivot (từ 1): [1, 2] | số lần đổi hàng: 1
rank(A) = số hàng khác 0 của A* = 2;  NumPy matrix_rank = 2

========================================================================
Bài 3: Điều kiện của tham số m để A(m) khả nghịch
========================================================================
Tính tay: det A(m) = −m³ + 3m − 2 = −(m−1)²(m+2)  ⇒ khả nghịch ⇔ m ≠ 1 và m ≠ −2.
Nội suy det(A(m)) qua m = [0.0, 1.0, 2.0, 3.0]: hệ số (c0..c3) = [-2.  3.  0. -1.]
Nghiệm của đa thức (NumPy np.roots) ≈ [-2.  1.  1.]
  m =  -2.0: det =    0.000 → KHÔNG khả nghịch
  m =   1.0: det =    0.000 → KHÔNG khả nghịch
  m =   0.0: det =   -2.000 → khả nghịch
  m =   2.0: det =   -4.000 → khả nghịch
  m =  -1.0: det =   -4.000 → khả nghịch
  m =   5.0: det = -112.000 → khả nghịch

========================================================================
Bài 4: Phương trình ma trận (X − A)Aᵀ = B
========================================================================
A =
 [[2. 1. 0.]
 [0. 3. 1.]
 [1. 0. 2.]] 
B =
 [[1. 2. 3.]
 [0. 1. 4.]
 [5. 6. 0.]]
det(A) = 13.0000 ≠ 0 ⇒ Aᵀ khả nghịch (det Aᵀ = det A).
Suy ra: (X − A)Aᵀ = B ⇔ X − A = B(Aᵀ)⁻¹ ⇔ X = B(Aᵀ)⁻¹ + A  (nhân bên PHẢI với (Aᵀ)⁻¹).
X =
 [[2.3846 1.2308 1.3077]
 [0.1538 2.6923 2.9231]
 [2.3846 2.2308 1.3077]]
Kiểm tra: max|(X−A)Aᵀ − B| = 8.88e-16;  |X − X_NumPy|max = 4.44e-16

========================================================================
Bài 5: Lũy thừa ma trận đường chéo
========================================================================
k =  0: diag(A^k) = [1. 1. 1.]  | sai lệch so với công thức: 0.0e+00, so với NumPy: 0.0e+00
k =  1: diag(A^k) = [ 2.  -1.   0.5]  | sai lệch so với công thức: 0.0e+00, so với NumPy: 0.0e+00
k =  2: diag(A^k) = [4.   1.   0.25]  | sai lệch so với công thức: 0.0e+00, so với NumPy: 0.0e+00
k =  5: diag(A^k) = [ 3.200e+01 -1.000e+00  3.125e-02]  | sai lệch so với công thức: 0.0e+00, so với NumPy: 0.0e+00
k = 10: diag(A^k) = [1.024000e+03 1.000000e+00 9.765625e-04]  | sai lệch so với công thức: 0.0e+00, so với NumPy: 0.0e+00
Công thức: Dᵏ = diag(d₁ᵏ, …, dₙᵏ); D⁰ = I.
```

## 4. Bài cơ bản tự đặt: ma trận 4×4 có tham số m

```text
========================================================================
Bài cơ bản tự đặt: ma trận 4×4 có tham số m
========================================================================
det A(0) = -8.0, det A(1) = -6.0 ⇒ det A(m) = 2·m + (-8) ⇒ suy biến khi m = 4
Đối chiếu NumPy: det A(4) = 0.00e+00,  det A(0) = -8.0000
rank A(4) = 3 (NumPy: 3) < 4;  rank A(3) = 4

m = 3: b = [4. 4. 0. 3.]; phân loại: LinearSystemInfo(status='unique', rank_A=4, rank_Ab=4, n_unknowns=4)
  Nghiệm Gauss–Jordan = [ 1.  2. -1.  1.];  NumPy = [ 1.  2. -1.  1.]

m = 4: b = [4. 4. 0. 4.]; phân loại: LinearSystemInfo(status='infinite', rank_A=3, rank_Ab=3, n_unknowns=4)
  Vector nhân v (cột của adj A) = [ 18. -12.   6.  -6.];  |A·v|max = 0.0e+00
  t = -1.0: x = x₀ + t·v = [-17.  14.  -7.   7.], max|Ax − b| = 0.0e+00
  t =  0.0: x = x₀ + t·v = [ 1.  2. -1.  1.], max|Ax − b| = 0.0e+00
  t =  0.5: x = x₀ + t·v = [10. -4.  2. -2.], max|Ax − b| = 0.0e+00
  t =  2.0: x = x₀ + t·v = [ 37. -22.  11. -11.], max|Ax − b| = 0.0e+00

m = 4, b' = b + y (y là hàng của adj A): phân loại: LinearSystemInfo(status='none', rank_A=3, rank_Ab=4, n_unknowns=4)
```

## 5. Bài ứng dụng ML: hồi quy tuyến tính bằng phương trình chuẩn + Gauss–Jordan

```text
========================================================================
Hồi quy tuyến tính: phương trình chuẩn + Gauss–Jordan tự cài
========================================================================
Dữ liệu (cột: 1, diện tích m², khoảng cách km | giá tỷ đồng):
   1    46.1    9.9 |  1.71
   1    87.6   11.5 |  3.77
   1    72.1    8.2 |  3.01
   1    63.3   12.6 |  2.36
   1    61.9    7.3 |  2.53
   1   101.1    5.7 |  4.90
   1   111.5    4.9 |  5.31
   1    46.0    4.2 |  2.50
   1    88.8    8.4 |  4.06
   1    56.8    7.0 |  2.67
   1   117.0   10.3 |  4.98
   1   112.8    1.2 |  6.10

w (Gauss–Jordan)     = [ 0.68483202  0.04790512 -0.11564064]
w (np.linalg.lstsq)  = [ 0.68483202  0.04790512 -0.11564064]
sai số tuyệt đối max = 1.11e-14; sai số tương đối max = 1.62e-14
RMSE (train) = 0.1447 tỷ; R² = 0.9884
Điều kiện chuẩn Xᵀ(y − Xw) ≈ 0: max|.| = 3.91e-13
Dự đoán nhà 75 m², cách 5 km: 3.6995 tỷ (lstsq: 3.6995; chênh 3.6e-15)
Dự đoán nhà 50 m², cách 12 km: 1.6924 tỷ (lstsq: 1.6924; chênh 3.6e-15)

cond(X) = 399; cond(XᵀX) = 1.6e+05 (≈ cond(X)² = 1.6e+05)
Cách 2: w = (XᵀX)⁻¹Xᵀy với inverse_gj: chênh so với solve_gj = 1.78e-15

========================================================================
Thí nghiệm sai số theo số điều kiện (hồi quy đa thức, x chưa chuẩn hóa)
========================================================================
 bậc d | cond(X)   | cond(XᵀX)  | sai số tương đối của w so với lstsq
     1 | 1.157e+01 |  1.339e+02 | 6.107e-16
     2 | 1.390e+02 |  1.933e+04 | 7.789e-16
     3 | 1.789e+03 |  3.200e+06 | 5.017e-14
     4 | 2.556e+04 |  6.532e+08 | 1.953e-12
     5 | 3.929e+05 |  1.544e+11 | 3.966e-11
     6 | 6.301e+06 |  3.970e+13 | 4.660e-10
     7 | 1.047e+08 |  1.097e+16 | 2.396e-08
     8 | 1.802e+09 |  3.229e+18 | SingularMatrixError (XᵀX gần suy biến; lstsq vẫn giải được)
```

**Ý nghĩa:** `w ≈ (0,685; 0,0479; −0,1156)`: mỗi m² tăng thêm ≈ 0,048 tỷ đồng, mỗi km xa trung tâm giảm ≈ 0,116 tỷ (hệ số "thật" khi sinh dữ liệu là 0,5; 0,05; −0,12, lệch vì có nhiễu và chỉ có 12 mẫu). Nghiệm tự cài khớp `np.linalg.lstsq` đến ≈ 1e-14, nên sai khác của mô hình do dữ liệu/nhiễu chứ không do thuật toán giải. R² ≈ 0,988 là trên tập huấn luyện, chưa phản ánh khả năng tổng quát hóa.
