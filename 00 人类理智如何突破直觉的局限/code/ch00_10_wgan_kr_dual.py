"""验证 WassersteinGAN 的数学核心：Kantorovich-Rubinstein 对偶与 1-Lipschitz 约束。

Martin Arjovsky 等 (ICML 2017) 的 WGAN 用 Wasserstein-1 距离替代 JS 散度：
    W1(P_r, P_g) = sup_{||f||_L <= 1}  E_{x~P_r}[f(x)] - E_{x~P_g}[f(x)]

本脚本在三处做自包含数值验证（仅 numpy + matplotlib）：
1. 一维情形 W1 有闭式：W1 = ∫ |F_r(x) - F_g(x)| dx；最优 Kantorovich 势
   f*(x) = ∫^x sign(F_r(t) - F_g(t)) dt，天然 1-Lipschitz，代入对偶差值应等于 W1。
2. 若放开 Lipschitz 约束（把 f 的斜率放大 k 倍），对偶差值被放大 k 倍并可超过 W1，
   说明 "1-Lipschitz" 不是工程细节，而是对偶上确界有限的必然条件。
3. 两个支撑分离的分布在拉开距离 d 时：JS 散度饱和到 log 2，W1 却线性增长——
   这正是 WGAN 用 W1 获得"处处有梯度"的必然性根据。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.seed(7) or np.random

# ---------- 1. 一维 W1 闭式 与 最优 Kantorovich 势 ----------
# 用经验 CDF 计算两个一维分布间的 W1
def empirical_w1(xs, xt):
    grid = np.linspace(min(xs.min(), xt.min()) - 0.5,
                       max(xs.max(), xt.max()) + 0.5, 2000)
    Fr = np.searchsorted(np.sort(xs), grid, side='right') / len(xs)
    Ft = np.searchsorted(np.sort(xt), grid, side='right') / len(xt)
    return grid, Fr, Ft, np.trapezoid(np.abs(Fr - Ft), grid)

xs = rng.normal(0.0, 1.0, 20000)          # 真实分布 N(0,1)
xt = rng.normal(1.5, 1.0, 20000)          # 生成分布 N(1.5,1)
grid, Fr, Ft, w1 = empirical_w1(xs, xt)

# 最优势：分部积分给出 f'(x)=sign(F_g-F_r)，故 f*(x)=∫sign(F_g-F_r)dt
# 斜率 ∈{-1,0,1}，天然 1-Lipschitz；代入对偶差 E_r[f]-E_g[f]=∫|F_r-F_g|=W1
sgn = np.sign(Ft - Fr)
f_star = np.concatenate([[0.0], np.cumsum((sgn[:-1] + sgn[1:]) / 2 * np.diff(grid))])

def interp(f, x):
    return np.interp(x, grid, f)

dual_val = interp(f_star, xs).mean() - interp(f_star, xt).mean()
print(f"一维闭式 W1                 = {w1:.4f}")
print(f"最优 1-Lipschitz 势的对偶值  = {dual_val:.4f}  (应≈W1)")
print(f"相对误差                    = {abs(dual_val - w1) / w1:.2%}")

# ---------- 2. 放开 Lipschitz 约束 → 对偶值可被任意放大 ----------
print("\n[斜率放大 k 倍时] 对偶值 / W1：")
for k in [1, 2, 5, 10]:
    print(f"  k={k:2d}: {(k * dual_val) / w1:6.2f}  (>1 说明约束被破坏后上确界发散)")

# ---------- 3. JS 饱和 vs W1 线性增长 ----------
# 两个窄高斯，中心距离 d 逐渐拉大（支撑几乎不重叠）
def js_shannon(samples_a, samples_b, bins=60):
    allv = np.concatenate([samples_a, samples_b])
    edges = np.linspace(allv.min(), allv.max(), bins + 1)
    pa = np.histogram(samples_a, bins=edges)[0] / len(samples_a) + 1e-12
    pb = np.histogram(samples_b, bins=edges)[0] / len(samples_b) + 1e-12
    m = (pa + pb) / 2
    return 0.5 * np.sum(pa * np.log(pa / m)) + 0.5 * np.sum(pb * np.log(pb / m))

ds = np.linspace(0.5, 20, 12)
js_vals, w1_vals = [], []
for d in ds:
    a = rng.normal(0, 0.3, 20000)
    b = rng.normal(d, 0.3, 20000)
    _, _, _, wd = empirical_w1(a, b)
    w1_vals.append(wd)
    js_vals.append(js_shannon(a, b))
js_vals = np.array(js_vals)
w1_vals = np.array(w1_vals)
print(f"\n支撑分离时 JS 散度范围: [{js_vals.min():.4f}, {js_vals.max():.4f}]  (log2={np.log(2):.4f})")
print(f"同一范围内 W1 范围     : [{w1_vals.min():.4f}, {w1_vals.max():.4f}]  (近似线性随 d 增长)")

# ---------- 可视化 ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.plot(grid, Fr, label=r'$F_r$（真实）', lw=2)
ax.plot(grid, Ft, label=r'$F_g$（生成）', lw=2)
ax.fill_between(grid, Fr, Ft, alpha=0.25, color='tab:orange', label=r'$|F_r-F_g|$ 积分 = W1')
ax.set_title('一维 W1 = CDF 之差面积'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(grid, f_star, color='tab:blue', lw=2)
ax.set_title('最优 Kantorovich 势 f*（1-Lipschitz）')
ax.set_xlabel('x'); ax.set_ylabel('f*(x)'); ax.grid(alpha=0.3)
ax.text(0.02, 0.05, '斜率 ∈ {-1,0,1}', transform=ax.transAxes, fontsize=10, color='tab:red')

ax = axes[2]
ax.plot(ds, js_vals, 'o-', label=r'JS 散度（饱和 → log2）', lw=2)
ax.axhline(np.log(2), ls='--', color='tab:red', alpha=0.7, label=r'$\log 2$')
ax.plot(ds, w1_vals / w1_vals.max() * np.log(2), 's--', label='W1（归一化后线性增长）', lw=2)
ax.set_title('分离越远：JS 饱和，W1 线性'); ax.set_xlabel('分布中心距离 d')
ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_00_10_wgan_kr_dual.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
