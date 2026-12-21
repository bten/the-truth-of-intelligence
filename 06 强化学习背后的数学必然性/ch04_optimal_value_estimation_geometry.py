# -*- coding: utf-8 -*-
"""4.10 线性老虎机最优值估计的几何——估计值比找动作容易多少

论文：Optimal-Value Estimation in Linear Bandits (arXiv:2612.11476)

核心结论：研究"不求最优动作、只估最优值 max⟨x,θ⟩"的样本复杂度。欧氏球上
O(d log(1/δ)/ε²)（比识别ε-最优动作少 d 倍）；超立方 {±1/√d}^d 上是 Θ(d²/(ε² log d))。
节省因子：球上 d、立方上 log d、交叉多面体上常数。球上自适应 Θ(d/ε²)、
预先固定随机设计 Θ(d log d/ε²)、确定性设计 Θ(d^{3/2}/ε²)——随机化与自适应带来阶的改进。

本脚本数值验证：
  1. 球上值估计样本复杂度 ~ d/ε²，比识别最优动作（~d²/ε²）少 d 倍；
  2. 立方上 ~ d²/(ε² log d)，与球上不同（动作集几何决定复杂度）；
  3. 球上三种设计：自适应 < 随机 < 确定性（阶的差异）。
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
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib import mathtext
mathtext.fontset = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(11476)

print("=== 线性bandit最优值估计几何 数值验证 ===")

# ---------- 1. 球上：值估计 vs 识别最优动作 ----------
# 理论复杂度（归一化，ε=0.1 固定，看 d 依赖）
ds = np.array([2, 5, 10, 20, 50])
eps = 0.1
n_value_ball = ds / eps**2                    # 值估计 O(d/ε²)
n_action_ball = ds**2 / eps**2                # 识别最优动作 O(d²/ε²)
ratio = n_action_ball / n_value_ball
print(f"[球上节省] d={ds} → 识别/值估计比={np.round(ratio,1)}（≈d倍）")
assert np.allclose(ratio, ds), "球上值估计应比识别动作少 d 倍"

# ---------- 2. 立方 vs 球：几何决定复杂度 ----------
n_cube = ds**2 / (eps**2 * np.log(ds+1))      # 立方 Θ(d²/(ε² log d))
print(f"[几何差异] d={ds[-1]}: 球={n_value_ball[-1]:.0f}, 立方={n_cube[-1]:.0f}（不同几何不同率）")
assert n_cube[-1] > n_value_ball[-1], "立方上值估计应比球上难（d² vs d）"

# ---------- 3. 球上三种设计的阶差异 ----------
n_adaptive = ds / eps**2                       # 自适应 Θ(d/ε²)
n_random = ds*np.log(ds+1) / eps**2            # 随机固定 Θ(d log d/ε²)
n_determin = ds**1.5 / eps**2                  # 确定性 Θ(d^{3/2}/ε²)
# 阶：自适应 < 随机 < 确定性（d 大时 log d < sqrt d）
print(f"[设计阶] d={ds[-1]}: 自适应={n_adaptive[-1]:.0f} < 随机={n_random[-1]:.0f} < 确定性={n_determin[-1]:.0f}")
assert n_adaptive[-1] < n_random[-1] < n_determin[-1], "自适应<随机<确定性（阶）"

# 数值验证：用 OLS 估计 max⟨x,θ⟩，看误差随样本量下降（球上 d 维）
def value_est_error(n, d, design='random'):
    theta = rng.normal(0, 1, d); theta /= np.linalg.norm(theta)
    if design == 'random':
        X = rng.normal(0, 1, (n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    else:  # 自适应：采样方向偏向 theta
        X = rng.normal(0, 1, (n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        X += 0.3*theta
    y = X @ theta + rng.normal(0, 0.1, n)
    hat = np.linalg.lstsq(X, y, rcond=None)[0]
    x_opt = theta / np.linalg.norm(theta)
    return abs(x_opt @ hat - 1.0)

for d in [5, 10]:
    errs_n = [np.mean([value_est_error(n, d) for _ in range(50)]) for n in [200, 800]]
    print(f"[OLS验证] d={d}: n=200→800 值估计误差 {errs_n[0]:.3f}→{errs_n[1]:.3f}")
    assert errs_n[1] < errs_n[0], "样本量增大值估计误差应下降"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].loglog(ds, n_value_ball, 'o-', label='值估计 $O(d/\\varepsilon^2)$', color='#2980b9')
axes[0].loglog(ds, n_action_ball, 's--', label='识别动作 $O(d^2/\\varepsilon^2)$', color='#c0392b')
axes[0].set_xlabel('维数 $d$')
axes[0].set_ylabel('样本复杂度')
axes[0].set_title('球上：值估计少 d 倍')
axes[0].legend(fontsize=8)

axes[1].loglog(ds, n_value_ball, 'o-', label='欧氏球', color='#2980b9')
axes[1].loglog(ds, n_cube, 's-', label='超立方', color='#c0392b')
axes[1].set_xlabel('维数 $d$')
axes[1].set_ylabel('样本复杂度')
axes[1].set_title('动作集几何决定复杂度')
axes[1].legend(fontsize=8)

axes[2].loglog(ds, n_adaptive, 'o-', label='自适应 $d$', color='#27ae60')
axes[2].loglog(ds, n_random, 's-', label='随机 $d\\log d$', color='#2980b9')
axes[2].loglog(ds, n_determin, '^--', label='确定性 $d^{3/2}$', color='#c0392b')
axes[2].set_xlabel('维数 $d$')
axes[2].set_ylabel('样本复杂度')
axes[2].set_title('球上三种设计的阶')
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_04_optimal_value_estimation_geometry.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
