"""验证 puncc 的核心：共形预测的覆盖-效率权衡 + 保序回归校准。

puncc 把点预测转成 calibrated 区间：覆盖保证（有效性）与区间宽度（效率）是一对
矛盾——要求覆盖越高，区间必然越宽。共形预测在给定 alpha 下给出"满足覆盖保证的
最窄区间"（统计效率）。

保序回归（PAVA, Pool Adjacent Violators）把任意打分校准成概率：拟合一个非递减
映射 g，使 E[Y|g(s)]≈g(s)。其单调性来自概率的序结构——打分越高，正例概率不应下降。

本脚本纯 NumPy 实现 PAVA，验证：
1. PAVA 输出单调非递减，且校准后 Brier 分数下降；
2. 共形区间随 alpha 减小而变宽、覆盖率上升（覆盖-效率权衡）；
3. 校准区间的经验覆盖贴合标称 1-alpha。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(23)


def pava(y, w=None):
    """保序回归：相邻违规合并算法（Pool Adjacent Violators Algorithm）。"""
    y = np.asarray(y, float)
    n = len(y)
    w = np.ones(n) if w is None else np.asarray(w, float)
    vals, weights, sizes = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); weights.append(wi); sizes.append(1)
        while len(vals) >= 2 and vals[-2] > vals[-1]:
            v2, w2, s2 = vals.pop(), weights.pop(), sizes.pop()
            v1, w1, s1 = vals.pop(), weights.pop(), sizes.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            weights.append(w1 + w2); sizes.append(s1 + s2)
    out = np.empty(n)
    i = 0
    for v, s in zip(vals, sizes):
        out[i:i + s] = v
        i += s
    return out


# ---- 1. 保序回归校准 ----
n = 4000
score = rng.beta(2, 5, n)             # 模型打分（未校准）
p_true = score ** 1.6                 # 真实正例概率（打分越高概率越高）
y = rng.binomial(1, p_true)
order = np.argsort(score)
score_s, y_s = score[order], y[order]
nb = 25
edges = np.linspace(0, 1, nb + 1)
bids = np.clip(np.digitize(score_s, edges) - 1, 0, nb - 1)
emp = np.array([y_s[bids == b].mean() if (bids == b).any() else b / nb for b in range(nb)])
cnt = np.array([(bids == b).sum() for b in range(nb)])
emp_iso = pava(emp, cnt)
# 按排序后的分桶索引回填校准值，保证 calib[order] 单调非降
calib = np.empty(n)
calib[order] = emp_iso[bids]
brier_raw = np.mean((score - y) ** 2)
brier_cal = np.mean((calib - y) ** 2)
print("=== 1. 保序回归校准 ===")
print(f"PAVA 单调性: min diff = {np.min(np.diff(calib[order])):.2e} (应>=0，即非降)")
print(f"Brier 分数: 校准前 {brier_raw:.5f} → 校准后 {brier_cal:.5f} (应下降)")

# ---- 2. 覆盖-效率权衡 ----
alphas = np.array([0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50])
n_cal, n_test = 500, 2000
xc = rng.uniform(-2, 2, n_cal); yc = xc ** 3 / 8 + rng.normal(0, 0.5, n_cal)
xt = rng.uniform(-2, 2, n_test); yt = xt ** 3 / 8 + rng.normal(0, 0.5, n_test)
xtr = rng.uniform(-2, 2, 100); ytr = xtr ** 3 / 8 + rng.normal(0, 0.5, 100)


def predict(z):
    F = lambda t: np.stack([np.ones_like(t), t, t ** 2, t ** 3], axis=-1)
    return F(z) @ np.linalg.lstsq(F(xtr), ytr, rcond=None)[0]


s_cal = np.abs(yc - predict(xc))
s_test = np.abs(yt - predict(xt))
covers, widths = [], []
for a in alphas:
    kk = min(n_cal, int(np.ceil((n_cal + 1) * (1 - a))))
    q = np.sort(s_cal)[kk - 1]
    covers.append(np.mean(s_test <= q))
    widths.append(2 * q)
print("\n=== 2. 覆盖-效率权衡 ===")
for a, cv, wd in zip(alphas, covers, widths):
    print(f"alpha={a:.2f}: 覆盖 {cv:.4f} (标称 {1-a:.2f}), 区间宽度 {wd:.4f}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
ax.plot(score_s, calib[order], 'r-', lw=2, label='PAVA 校准')
ax.plot(score_s, score_s, 'k--', lw=1, label='恒等（未校准）')
ax.set_xlabel('打分'); ax.set_ylabel('校准后概率'); ax.set_title('(a) 保序回归校准曲线'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
ax2 = ax.twinx()
ax.plot(alphas, covers, 'o-', color='tab:blue', label='经验覆盖')
ax.plot(alphas, 1 - alphas, 'k--', label='标称 1-alpha')
ax2.plot(alphas, widths, 's-', color='tab:red', label='区间宽度')
ax.set_xlabel('alpha'); ax.set_ylabel('覆盖率'); ax2.set_ylabel('区间宽度', color='tab:red')
ax.set_title('(b) 覆盖-效率权衡'); ax.legend(fontsize=8, loc='center left'); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(alphas, np.array(covers) - (1 - alphas), 'o-', color='tab:green')
ax.axhline(0, color='k', ls='--')
ax.set_xlabel('alpha'); ax.set_ylabel('覆盖 - 标称'); ax.set_title('(c) 覆盖误差（>=0 即保证）'); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_01_12_puncc_calibration.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
