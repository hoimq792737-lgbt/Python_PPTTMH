# Ghi chú ôn vấn đáp (tự đọc, tự giải thích lại bằng lời của mình)

1. **`multiply` làm gì?** Ba vòng lặp i, j, k: `c[i][j] += a[i][k]*b[k][j]`. Kích thước (m×p)(p×n) → m×n; O(mpn).
2. **`matrix_power` vì sao nhanh?** Bình phương liên tiếp: `A^13 = A^8·A^4·A^1` (13 = 1101₂) → ~log₂k phép nhân ma trận thay vì k−1.
3. **Laplace là O(n!)** vì `T(n) = n·T(n−1)` ⇒ T(n) ≈ n!. Cơ sở 1×1, 2×2 chỉ làm giảm hằng số.
4. **`det_gauss`:** khử xuống tam giác trên, mỗi lần đổi hàng nhân det với −1, kết quả = ±tích đường chéo. Cộng bội hàng không đổi det. ~(2/3)n³ phép toán.
5. **Pivot một phần:** chọn |phần tử| lớn nhất ở cột đang xét để hệ số khử |λ| ≤ 1; tránh chia cho số rất nhỏ. Ví dụ [[1e-20,1],[1,1]] trong `analysis.md`.
6. **Hạng:** số pivot của dạng bậc thang; ma trận m×n nên rank ≤ min(m,n); cột không có pivot ≈ biến tự do.
7. **Gauss–Jordan:** (A|I) → (I|A⁻¹); khác Gauss ở chỗ khử cả phía trên pivot và chia hàng pivot cho pivot.
8. **adj/det:** `A·adj(A) = det(A)·I`; adj là chuyển vị của ma trận phần bù đại số; cần n² định thức con ⇒ đắt, chỉ dùng n nhỏ.
9. **Vì sao `inverse_gj` ném lỗi thay vì trả `inf`/số lớn?** Trả kết quả sai nguy hiểm hơn báo lỗi; ngưỡng tương đối 1e-12·max|a|.
10. **Hồi quy:** `w = argmin‖Xw−y‖²` ⇒ gradient `2Xᵀ(Xw−y)=0` ⇒ `(XᵀX)w = Xᵀy`; XᵀX khả nghịch ⇔ các cột của X độc lập tuyến tính; cond(XᵀX) = cond(X)².
11. **Thứ tự nhân (X−A)Aᵀ=B:** `Aᵀ` nằm bên phải nên nhân `(Aᵀ)⁻¹` bên phải hai vế.
12. **Kronecker–Capelli:** rank A < rank(A|b) ⇒ vô nghiệm; bằng nhau và = số ẩn ⇒ duy nhất; bằng nhau và < số ẩn ⇒ vô số nghiệm.
