import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import matplotlib.pyplot as plt
from mlmath.code1 import gradient_descent, newton_method

# Hàm cần cực tiểu hóa: f(x, y) = (x-2)^2 + 2(y+1)^2, nghiệm đúng (2, -1)
f = lambda z: (z[0] - 2) ** 2 + 2 * (z[1] + 1) ** 2
grad = lambda z: np.array([2 * (z[0] - 2), 4 * (z[1] + 1)])
hess = lambda z: np.array([[2.0, 0.0], [0.0, 4.0]])
x0 = [-2.0, 2.0]                         # điểm bắt đầu

# Chạy các phương pháp
runs = {
    "GD bước cố định 0.1":   gradient_descent(f, grad, x0, learning_rate=0.1),
    "GD backtracking":       gradient_descent(f, grad, x0, learning_rate=1.0, backtracking=True),
    "GD momentum 0.8":       gradient_descent(f, grad, x0, learning_rate=0.05, momentum=0.8),
    "Newton":                newton_method(f, grad, hess, x0),
}

# Vẽ đường đồng mức
gx, gy = np.meshgrid(np.linspace(-3, 4, 300), np.linspace(-2.5, 3, 300))
gz = (gx - 2) ** 2 + 2 * (gy + 1) ** 2
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].contour(gx, gy, gz, levels=20, cmap="Greys")

# Vẽ quỹ đạo từng phương pháp
for name, r in runs.items():
    p = r["path"]
    ax[0].plot(p[:, 0], p[:, 1], "o-", markersize=3, label=f"{name} ({r['iterations']} vòng)")
    ax[1].semilogy(r["history"] - 0.0 + 1e-16, label=name)
ax[0].plot(*x0, "ks", label="điểm đầu")
ax[0].plot(2, -1, "r*", markersize=14, label="nghiệm (2, -1)")
ax[0].set_title("Đường đồng mức và quỹ đạo hội tụ")
ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].legend(fontsize=8)
ax[1].set_title("f(x_k) theo vòng lặp (thang log)")
ax[1].set_xlabel("vòng lặp"); ax[1].set_ylabel("f"); ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(Path(__file__).with_name("quydao_gd_newton.png"), dpi=150)
plt.show()

# In bảng so sánh số vòng lặp
for name, r in runs.items():
    print(f"{name:25s} vòng lặp = {r['iterations']:4d}  nghiệm = {np.round(r['x'], 5)}  hội tụ = {r['converged']}")
