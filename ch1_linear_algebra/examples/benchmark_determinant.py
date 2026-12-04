"""Đo thời gian thực thi: định thức Laplace O(n!) so với khử Gauss O(n³).

Chạy:  python examples/benchmark_determinant.py [--max-laplace 9] [--quick]
Ghi:   docs/benchmark_determinant.csv, docs/benchmark_determinant.md, docs/benchmark_determinant.png
Số liệu là trung vị của nhiều lần đo (time.perf_counter) trên máy đang chạy, nên thay đổi theo máy.
"""
import argparse
import csv
import math
import platform
import statistics
import time

import numpy as np

from _common import ROOT, header
from mlmath import det_gauss, det_laplace

DOCS = ROOT / "docs"


def timeit(func, A, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(A)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def run(max_laplace: int, quick: bool) -> list[dict]:
    rng = np.random.default_rng(0)
    gauss_sizes = list(range(2, max_laplace + 1)) + ([] if quick else [15, 20, 30, 50, 75, 100, 150, 200])
    rows = []
    for n in gauss_sizes:
        A = rng.normal(size=(n, n))
        reps_g = 7 if n <= 100 else 3
        t_g = timeit(det_gauss, A, reps_g)
        row = {"n": n, "t_gauss": t_g, "t_laplace": None, "rel_diff": None, "det_numpy": float(np.linalg.det(A))}
        d_g = det_gauss(A)
        if n <= max_laplace:
            reps_l = 5 if n <= 7 else 3 if n <= 8 else 1
            row["t_laplace"] = timeit(det_laplace, A, reps_l)
            row["rel_diff"] = abs(det_laplace(A) - d_g) / max(abs(d_g), 1e-300) if n <= 8 else abs(row["det_numpy"] - d_g) / abs(d_g)
        row["rel_err_gauss_vs_numpy"] = abs(d_g - row["det_numpy"]) / abs(row["det_numpy"])
        rows.append(row)
        lap = f"{row['t_laplace']:.3e}s" if row["t_laplace"] is not None else "   (bỏ qua)"
        print(f"n={n:>3}  Laplace={lap}  Gauss={t_g:.3e}s  |Gauss−NumPy|/|det|={row['rel_err_gauss_vs_numpy']:.1e}")
    return rows


def save(rows: list[dict]) -> None:
    DOCS.mkdir(exist_ok=True)
    with open(DOCS / "benchmark_determinant.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "t_laplace_s", "t_gauss_s", "ratio_laplace_over_gauss", "rel_err_gauss_vs_numpy"])
        for r in rows:
            ratio = r["t_laplace"] / r["t_gauss"] if r["t_laplace"] else ""
            w.writerow([r["n"], r["t_laplace"] if r["t_laplace"] is not None else "", r["t_gauss"], ratio, r["rel_err_gauss_vs_numpy"]])
    lines = [f"Máy đo: {platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}.",
             "Thời gian = trung vị của nhiều lần đo, ma trận ngẫu nhiên chuẩn tắc (seed = 0).", "",
             "| n | Laplace (s) | Gauss (s) | Laplace / Gauss | sai số tương đối Gauss so với NumPy |",
             "|---:|---:|---:|---:|---:|"]
    for r in rows:
        lap = f"{r['t_laplace']:.3e}" if r["t_laplace"] is not None else "—"
        ratio = f"{r['t_laplace'] / r['t_gauss']:.1f}×" if r["t_laplace"] else "—"
        lines.append(f"| {r['n']} | {lap} | {r['t_gauss']:.3e} | {ratio} | {r['rel_err_gauss_vs_numpy']:.1e} |")
    (DOCS / "benchmark_determinant.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C_LAP, C_GAU = "#c0392b", "#1f6fb2"   # tương phản tốt, phân biệt được khi mù màu đỏ-lục (khác độ sáng + marker khác)
    lap = [(r["n"], r["t_laplace"]) for r in rows if r["t_laplace"] is not None]
    gau_small = [(r["n"], r["t_gauss"]) for r in rows if r["t_laplace"] is not None]
    gau_all = [(r["n"], r["t_gauss"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    ax = axes[0]
    ax.semilogy(*zip(*lap), "o-", color=C_LAP, lw=2, ms=6, label="Laplace  O(n!)")
    ax.semilogy(*zip(*gau_small), "s-", color=C_GAU, lw=2, ms=6, label="Gauss  O(n³)")
    n0, t0 = lap[-1]
    ns = [n for n, _ in lap]
    ax.semilogy(ns, [t0 * math.factorial(n) / math.factorial(n0) for n in ns], "--", color="#888", lw=1, label="tham chiếu c·n! (khớp tại n lớn nhất)")
    ax.set_xlabel("cỡ ma trận n"); ax.set_ylabel("thời gian (giây, thang log)")
    ax.set_title("Cùng cỡ nhỏ: Laplace tăng theo n!", fontsize=11)
    ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    big = [(n, t) for n, t in gau_all if n >= 10]
    if len(big) < 2:  # chế độ --quick: không có cỡ lớn để vẽ
        big = gau_all
    ax.loglog(*zip(*big), "s-", color=C_GAU, lw=2, ms=6, label="Gauss  O(n³) (đo)")
    nb, tb = big[-1]
    ax.loglog([n for n, _ in big], [tb * (n / nb) ** 3 for n, _ in big], "--", color="#888", lw=1, label="tham chiếu c·n³")
    ax.set_xlabel("cỡ ma trận n (thang log)"); ax.set_ylabel("thời gian (giây, thang log)")
    ax.set_title("Gauss mở rộng tới n lớn: đường thẳng độ dốc ≈ 3", fontsize=11)
    ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(DOCS / "benchmark_determinant.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-laplace", type=int, default=9)
    ap.add_argument("--quick", action="store_true", help="chỉ đo n nhỏ (dùng cho kiểm thử nhanh)")
    args = ap.parse_args()
    header("Benchmark định thức: Laplace O(n!) vs Gauss O(n³)")
    rows = run(args.max_laplace, args.quick)
    save(rows)
    plot(rows)
    print(f"\nĐã ghi kết quả vào {DOCS}")


if __name__ == "__main__":
    main()
