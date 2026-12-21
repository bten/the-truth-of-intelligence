# -*- coding: utf-8 -*-
"""2.21 β-number：度量数据集的 d 维几何振荡
论文：β-number and Its Applications to Data Science (arXiv:2611.19379)

核心思想：
β-number 衡量一个集合 K 在某个尺度 r、某点 x 附近偏离最佳 d 维平面的程度：

    β_K^d(x,r) = inf_{L: d维平面} (1/r) * sup_{y in K∩B(x,r)} dist(y, L)

几何测度论中，β-number 的平方和正是"均匀rectifiable集"的判据
（Jones β-number / Analyst's Traveling Salesman Theorem）。
本脚本用 PCA 作为最佳 d 维平面的近似，数值验证：
  A. 直线上的点 β≈0；平面曲线 β 小；三维散点 β 大；
  B. β^2(r) 随尺度 r 的标度行为（对 d 维流形 β^2 ~ 常数/衰减）。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(19379)


def beta_number(points, d=1):
    """用 PCA 近似最佳 d 维平面，返回归一化残余振荡 β = sqrt(残余方差/总方差)。"""
    pts = points - points.mean(axis=0)
    # SVD 取前 d 个主方向，残差为其余方向的能量
    _, s, Vt = np.linalg.svd(pts, full_matrices=True)
    var = s ** 2
    residual = var[d:].sum()
    total = var.sum()
    return np.sqrt(residual / (total + 1e-12))


fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ---------- A. 不同本征维数的数据 β ----------
ax = axes[0]
n = 400
t = np.linspace(-1, 1, n)
line = np.column_stack([t, np.zeros(n), np.zeros(n)])          # 1D 直线
curve = np.column_stack([t, t**2, np.zeros(n)])                # 1D 曲线(二次)
plane = np.column_stack([rng.uniform(-1,1,n), rng.uniform(-1,1,n), np.zeros(n)])  # 2D 平面
cloud = rng.uniform(-1, 1, (n, 3))                             # 3D 散点
datasets = {'1D 直线': line, '1D 二次曲线': curve, '2D 平面': plane, '3D 散点': cloud}
for d in [1, 2]:
    xs = list(datasets.keys())
    betas = [beta_number(datasets[k], d=d) for k in xs]
    ax.bar(np.arange(len(xs)) + (d-1)*0.35, betas, width=0.35,
           alpha=.8, label=f'd={d} (最佳平面维数)')
ax.set_xticks(np.arange(len(xs)) + 0.175)
ax.set_xticklabels(list(datasets.keys()), rotation=15, fontsize=9)
ax.set_ylabel('β-number (归一化振荡)')
ax.set_title('(A) 本征维数越低，β 越小'); ax.legend(); ax.grid(alpha=.3, axis='y')

# ---------- B. β^2 随观测尺度 r 的衰减（1D 曲线上取局部邻域）----------
ax = axes[1]
base = curve
radii = np.linspace(0.05, 0.8, 12)
beta_sq = []
for r in radii:
    vals = []
    for i in range(0, n, 10):
        center = base[i]
        dist = np.linalg.norm(base - center, axis=1)
        local = base[dist <= r]
        if len(local) >= 5:
            vals.append(beta_number(local, d=1) ** 2)
    beta_sq.append(np.mean(vals) if vals else np.nan)
beta_sq = np.array(beta_sq)
ax.plot(radii, beta_sq, 'o-', color='#2ca02c', lw=2, label='实测 $\\beta^2(r)$')
# 二次曲线局部：偏离直线的量 ~ r^2，故 beta^2 ~ r^2
ax.plot(radii, 0.18 * radii**2, '--', color='#d62728', lw=2, label='$C r^2$ 参考')
slope = np.polyfit(np.log(radii[2:]), np.log(beta_sq[2:]), 1)[0]
ax.set_xlabel('邻域尺度 r'); ax.set_ylabel('$\\beta^2(r)$')
ax.set_title(f'(B) 局部标度：斜率={slope:.2f} (二次曲线≈2)'); ax.legend(); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_00_02_beta_number.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'd=1 时直线 β={beta_number(line,1):.4f}, 二次曲线 β={beta_number(curve,1):.4f}, 3D散点 β={beta_number(cloud,1):.4f}')
print(f'β^2 随 r 的标度斜率 = {slope:.3f}')
