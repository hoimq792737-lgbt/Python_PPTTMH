"""Kiểm thử tự động cho Mini-pipeline ML tích hợp (Phần C1 — Chương 1 → Chương 6)."""

from __future__ import annotations

from integration.pipeline import run_integrated_pipeline


def test_integrated_pipeline_end_to_end(tmp_path):
    out_png = tmp_path / "pipeline_summary.png"
    res = run_integrated_pipeline(k_pca=5, lam=0.05, seed=42, save_plot=out_png)

    # Ch.2: PCA khớp sklearn & hiệp phương sai không gian chiếu xác định dương
    assert res["pca_var_diff_vs_sklearn"] < 1e-6
    assert res["pca_explained_var_sum"] > 0.80
    assert res["cov_z_is_pd"] is True
    assert res["cov_z_chol_err"] < 1e-10

    # Ch.3: Gradient checking & Hessian PD
    assert res["grad_check_rel_err"] < 1e-7
    assert res["hess_is_pd"] is True

    # Ch.1 + Ch.5: GD & Newton đều hội tụ khớp scipy, Newton ít vòng lặp hơn hẳn GD
    assert res["gd_converged"] is True
    assert res["newton_converged"] is True
    assert res["gd_w_diff_vs_scipy"] < 1e-5
    assert res["newton_w_diff_vs_scipy"] < 1e-6
    assert res["newton_iters"] < res["gd_iters"]

    # Ch.4 + Ch.6: Accuracy cao trên tập test, CI 95% hợp lệ bao quanh MLE, GGC hoạt động tốt
    lo, hi = res["logistic_ci95_wilson"]
    assert 0.85 <= res["logistic_test_accuracy_mle"] <= 1.0
    assert lo < res["logistic_test_accuracy_mle"] < hi
    assert res["ggc_test_accuracy"] >= 0.85
    assert out_png.exists() and out_png.stat().st_size > 5000
