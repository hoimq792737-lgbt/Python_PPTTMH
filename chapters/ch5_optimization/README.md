# Chương 5 – Các bài toán tối ưu

Cài đặt các bài toán tối ưu của Chương 5: kiểm tra lồi, quy hoạch tuyến tính
(nhà xuất bản, vận tải, cắt vật liệu), gradient descent và Newton, nhân tử Lagrange,
quy hoạch toàn phương (thuyền đến đảo) và Logistic Regression có L2.

## Cấu trúc

```
ch5_optimization/
├── src/mlmath/
│   ├── code1.py   # kho công thức, kiểm tra lồi, GD, Newton, Lagrange
│   ├── code2.py   # LP, vận tải, cắt vật liệu, QP, Logistic Regression
│   └── code3.py   # bộ phân tích đề và hai bài tự đặt
├── tests/         # kiểm thử pytest
├── examples/
│   ├── app_ch5.py       # giao diện Streamlit
│   └── ve_quydao.py     # vẽ đường đồng mức + quỹ đạo GD/Newton
├── docs/          # checklist kiểm chứng và danh mục rủi ro
├── spec.md  prompts.md  PROMPT_LOG.md  analysis.md
├── pyproject.toml  requirements.txt
```

## Chạy

Đứng trong thư mục `ch5_optimization`:

```bash
py -m pip install -r requirements.txt
py -m pytest -q                              # chạy kiểm thử (kỳ vọng 27 passed)
py -m streamlit run examples/app_ch5.py      # giao diện
py examples/ve_quydao.py                     # vẽ quỹ đạo GD/Newton
```

## Lưu ý

- Kiểm tra lồi bằng lấy mẫu và quét Hessian nhiều điểm chỉ là kiểm tra gần đúng,
  không thay cho chứng minh toán học.
- Gradient descent dừng theo chuẩn gradient; kết quả có cờ `converged` và `grad_norm`.
  Backtracking dùng điều kiện Armijo.
- Vận tải không cân bằng hiện báo lỗi yêu cầu thêm điểm giả (chưa tự thêm).
