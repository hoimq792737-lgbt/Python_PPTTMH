"""Cụm module giải toán thống nhất cho toàn bộ 6 chương Phương pháp Toán học trong Học máy.

Cấu trúc cụm file `solvers/`:
- `ch1_linear_algebra.py` : Chương 1 – Ma trận, Định thức, Hạng, Nghịch đảo & Hồi quy PT chuẩn
- `ch2_vector_spaces.py`  : Chương 2 – Không gian Vector, Ánh xạ tuyến tính, Chéo hóa & PCA
- `ch3_matrix_calculus.py`: Chương 3 – Giải tích Ma trận, Taylor, Cực trị & Numerical Gradient
- `ch4_probability.py`    : Chương 4 – Tổ hợp, Bayes, Phân phối, Định lý giới hạn & Naive Bayes
- `ch5_optimization.py`   : Chương 5 – Kiểm tra lồi, QHTT, GD/Newton, Lagrange, QP & Logistic L2
- `ch6_estimation.py`     : Chương 6 – Đặc trưng mẫu, Khoảng tin cậy, OLS, MLE, MAP & GGC/Ridge
- `runner.py`             : Chạy thử & kiểm chứng Oracle toàn bộ 6 chương (12/12 nhóm bài)
"""

from . import (
    ch1_linear_algebra,
    ch2_vector_spaces,
    ch3_matrix_calculus,
    ch4_probability,
    ch5_optimization,
    ch6_estimation,
)

CHAPTER_METADATA = [
    {
        "id": "ch1",
        "title": "Chương 1: Ma trận – Định thức",
        "module": "solvers/ch1_linear_algebra.py",
        "sources": [
            "chapters/ch1_linear_algebra/src/mlmath/ch1.py",
            "chapters/ch1_linear_algebra/examples/lecture_examples.py",
            "chapters/ch1_linear_algebra/examples/linear_regression.py",
            "chapters/ch1_linear_algebra/examples/custom_basic_problem.py",
            "chapters/ch1_linear_algebra/examples/benchmark_determinant.py",
        ],
    },
    {
        "id": "ch2",
        "title": "Chương 2: Không gian Vector & Ánh xạ",
        "module": "solvers/ch2_vector_spaces.py",
        "sources": [
            "chapters/ch2_vector_spaces/src/Cthuc.py",
            "chapters/ch2_vector_spaces/src/Cthucp.py",
            "chapters/ch2_vector_spaces/src/Cthucpp.py",
            "chapters/ch2_vector_spaces/examples/Solve.py",
        ],
    },
    {
        "id": "ch3",
        "title": "Chương 3: Giải tích Ma trận",
        "module": "solvers/ch3_matrix_calculus.py",
        "sources": [
            "chapters/ch3_matrix_calculus/src/matrix_calculus.py",
            "chapters/ch3_matrix_calculus/src/ch3.py",
            "chapters/ch3_matrix_calculus/src/bt.py",
            "chapters/ch3_matrix_calculus/src/cthuc.py",
            "chapters/ch3_matrix_calculus/src/ch3_formulas_sympy.py",
            "chapters/ch3_matrix_calculus/src/sympy_extrema_demo.py",
        ],
    },
    {
        "id": "ch4",
        "title": "Chương 4: Tổ hợp & Xác suất",
        "module": "solvers/ch4_probability.py",
        "sources": [
            "chapters/ch4_probability/src/combinatorics.py",
            "chapters/ch4_probability/src/bayes.py",
            "chapters/ch4_probability/src/distributions.py",
            "chapters/ch4_probability/src/discrete_rv.py",
            "chapters/ch4_probability/src/inequalities_limit.py",
            "chapters/ch4_probability/src/bivariate_discrete.py",
            "chapters/ch4_probability/src/multivariate_normal.py",
            "chapters/ch4_probability/src/custom_problems.py",
        ],
    },
    {
        "id": "ch5",
        "title": "Chương 5: Các bài toán Tối ưu",
        "module": "solvers/ch5_optimization.py",
        "sources": [
            "chapters/ch5_optimization/src/mlmath/code1.py",
            "chapters/ch5_optimization/src/mlmath/code2.py",
            "chapters/ch5_optimization/src/mlmath/code3.py",
            "chapters/ch5_optimization/examples/app_ch5.py",
            "chapters/ch5_optimization/examples/ve_quydao.py",
        ],
    },
    {
        "id": "ch6",
        "title": "Chương 6: Thống kê & Ước lượng",
        "module": "solvers/ch6_estimation.py",
        "sources": [
            "chapters/ch6_estimation/src/foundations_ch1_3_5.py",
            "chapters/ch6_estimation/src/quantiles.py",
            "chapters/ch6_estimation/src/sample_stats.py",
            "chapters/ch6_estimation/src/confidence_intervals.py",
            "chapters/ch6_estimation/src/ols.py",
            "chapters/ch6_estimation/src/mle.py",
            "chapters/ch6_estimation/src/map_estimation.py",
            "chapters/ch6_estimation/src/custom_problems.py",
        ],
    },
]

__all__ = [
    "CHAPTER_METADATA",
    "ch1_linear_algebra",
    "ch2_vector_spaces",
    "ch3_matrix_calculus",
    "ch4_probability",
    "ch5_optimization",
    "ch6_estimation",
]
