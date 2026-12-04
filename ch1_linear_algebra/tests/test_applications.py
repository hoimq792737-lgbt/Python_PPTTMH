"""Kiểm thử các bài tập (examples/): đối chiếu với NumPy và với đáp án tính tay."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import custom_basic_problem as basic  # noqa: E402
import lecture_examples as lec  # noqa: E402
import linear_regression as reg  # noqa: E402
from mlmath import multiply, transpose  # noqa: E402


@pytest.fixture(autouse=True)
def _quiet(capsys):
    yield


def test_problem1_det_and_inverse():
    r = lec.problem1()
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
    assert r["det"] == pytest.approx(2.0) and r["det_laplace"] == pytest.approx(2.0)
    expected = 0.5 * np.array([[-3, -3, 4], [2, 2, -2], [-1, 1, 0]])  # tính tay
    assert np.allclose(r["inv_gj"], expected) and np.allclose(r["inv_adj"], expected)
    assert np.allclose(r["inv_gj"], np.linalg.inv(A))
    assert r["residual"] < 1e-12


def test_problem2_rank():
    r = lec.problem2()
    A = np.array([[0, 2, 1, -1, 3], [1, 2, 0, 0, 1], [1, 4, 1, -1, 4]], dtype=float)
    assert r["rank"] == 2 == np.linalg.matrix_rank(A)
    assert r["steps"] and "Đổi chỗ" in r["steps"][0]


def test_problem3_parameter_condition():
    r = lec.problem3()
    assert np.allclose(r["coeffs"], [-2, 3, 0, -1])        # −m³ + 3m − 2 (tính tay)
    assert np.allclose(r["roots"], [-2, 1, 1], atol=1e-6)  # np.roots đối chiếu
    for m, (d, status) in r["table"].items():
        singular = m in (1.0, -2.0)
        assert (status == "KHÔNG khả nghịch") == singular
        assert d == pytest.approx(-(m - 1) ** 2 * (m + 2), abs=1e-9)
        A = np.array([[1, 1, m], [1, m, 1], [m, 1, 1]], dtype=float)
        assert (abs(np.linalg.det(A)) < 1e-9) == singular


def test_problem4_matrix_equation():
    r = lec.problem4()
    A, B, X = r["A"], r["B"], r["X"]
    assert np.allclose((X - A) @ A.T, B, atol=1e-12)       # thay lại vào phương trình
    assert np.allclose(X, r["X_np"], atol=1e-12)
    assert r["error"] < 1e-12


def test_problem5_diagonal_power():
    r = lec.problem5()
    assert all(e1 == 0.0 and e2 == 0.0 for e1, e2 in r["errors"].values())


def test_custom_basic_problem():
    r = basic.solve_problem()
    assert r["alpha"] == 2 and r["beta"] == -8 and r["m0"] == 4            # det A(m) = 2m − 8 (tính tay)
    for m in (0.0, 1.0, 3.0, 4.0, 7.0):                                     # đối chiếu NumPy
        assert np.linalg.det(basic.A_of(m)) == pytest.approx(2 * m - 8, abs=1e-9)
    assert r["info_unique"].status == "unique"
    assert np.allclose(r["x3"], r["x_true"]) and np.allclose(r["x3"], np.linalg.solve(basic.A_of(3), r["b3"]))
    A0 = basic.A_of(4.0)
    assert r["info_infinite"].status == "infinite"
    assert np.linalg.matrix_rank(A0) == 3
    assert np.linalg.matrix_rank(np.column_stack([A0, r["b_consistent"]])) == 3
    assert np.allclose(A0 @ r["null_vector"], 0)
    assert all(e < 1e-9 for e in r["residuals"])
    assert r["info_none"].status == "none"
    assert np.linalg.matrix_rank(np.column_stack([A0, r["b_bad"]])) == 4


def test_regression_matches_lstsq():
    r = reg.main_experiment()
    X, y = r["X"], r["y"]
    w_ref = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(r["w"], w_ref, rtol=1e-9, atol=1e-10)
    assert r["abs_err"].max() < 1e-9
    assert np.allclose(r["w_inv"], r["w"], atol=1e-9)
    assert np.max(np.abs(r["grad"])) < 1e-9                  # Xᵀ(y − Xw) = 0
    assert 0.9 < r["r2"] <= 1.0
    assert np.allclose(r["y_new"], r["y_new_ref"], atol=1e-10)


def test_regression_exact_line_recovered():
    x = np.arange(6, dtype=float)
    X = np.column_stack([np.ones(6), x])
    y = 1.0 + 2.0 * x                                        # đáp án tính tay: w = (1, 2)
    assert np.allclose(reg.fit_normal_equations(X, y), [1.0, 2.0])


def test_regression_random_datasets_vs_lstsq():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
        y = rng.normal(size=30)
        assert np.allclose(reg.fit_normal_equations(X, y), np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-9)


def test_regression_collinear_features_reported_not_garbage():
    from mlmath import SingularMatrixError
    x = np.arange(8, dtype=float)
    X = np.column_stack([np.ones(8), x, 2 * x])              # cột 3 = 2 × cột 2 ⇒ XᵀX suy biến
    with pytest.raises(SingularMatrixError):
        reg.fit_normal_equations(X, x)


def test_conditioning_error_grows_with_cond():
    rows = reg.conditioning_experiment()
    ok = [r for r in rows if r["rel_err"] is not None]
    assert ok[-1]["rel_err"] > ok[0]["rel_err"]
    assert all(r["rel_err"] < 1e-3 for r in ok)
    assert all(r["cond_XtX"] > r["cond_X"] for r in rows)


def test_benchmark_quick_run_agrees_between_methods(tmp_path, monkeypatch):
    import benchmark_determinant as bench
    monkeypatch.setattr(bench, "DOCS", tmp_path)
    rows = bench.run(max_laplace=6, quick=True)
    assert [r["n"] for r in rows] == [2, 3, 4, 5, 6]
    assert all(r["t_laplace"] > 0 and r["t_gauss"] > 0 for r in rows)
    assert all(r["rel_err_gauss_vs_numpy"] < 1e-9 for r in rows)
    bench.save(rows)
    assert (tmp_path / "benchmark_determinant.csv").exists()
