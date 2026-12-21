# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：齐次多项式不等式的机器证明（差分代换）
复现 archives/2747 的核心技巧：对称齐次不等式可用差分代换化为非负系数多项式。
对 a,b,c≥0，设 a=x+y+z, b=y+z, c=z（x,y,z≥0），代入齐次不等式后若所有系数≥0，
则不等式得证（"牺牲计算简便性换取证明有效性"）。
以 a³+b³+c³≥3abc 为例展示代换后系数全非负。
"""
import os
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

a, b, c, x, y, z = sp.symbols('a b c x y z', nonnegative=True)

# --- 1) 差分代换：a=x+y+z, b=y+z, c=z ---
sub = {a: x+y+z, b: y+z, c: z}
expr = a**3 + b**3 + c**3 - 3*a*b*c
expanded = sp.expand(expr.subs(sub))
print("=" * 62)
print("原不等式：a³+b³+c³−3abc ≥ 0")
print("差分代换 a=x+y+z, b=y+z, c=z 后：")
print("  ", sp.factor(expanded))
print("  展开式（应按非负系数排列）：", expanded)

poly = sp.Poly(expanded, x, y, z)
coeffs = list(poly.coeffs())
print("  系数：", coeffs)
print("  全部系数≥0 =", all(c >= 0 for c in coeffs), "（故不等式对 a≥b≥c≥0 成立）")

# --- 2) 数值验证不等式 ---
import numpy as np
rng = np.random.default_rng(0)
vals = []
for _ in range(10000):
    A, B, C = rng.random(3)*10
    lhs = A**3 + B**3 + C**3 - 3*A*B*C
    vals.append(lhs)
print("=" * 62)
print("随机 10000 组 a,b,c≥0：a³+b³+c³−3abc 最小值 = %.6f（应 ≥0）" % min(vals))

# --- 3) 差分代换的几何：排序后限制到 a≥b≥c ---
# 对称不等式可在排序锥 a≥b≥c 上验证，代换保证 x,y,z≥0
order_ok = all((p >= 0) for p in coeffs)
print("  对称不等式只需在 a≥b≥c 排序锥上证明（WLOG），差分代换正好参数化该锥")

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(vals, bins=40, color='tab:blue')
axes[0].axvline(0, color='r', ls='--', lw=1)
axes[0].set_xlabel('a³+b³+c³−3abc'); axes[0].set_ylabel('频数'); axes[0].set_title('不等式左端恒 ≥ 0')

# 差分代换锥：x,y,z≥0 → a≥b≥c
xyz = np.abs(rng.standard_normal((500, 3)))
Axyz = xyz[:,0]+xyz[:,1]+xyz[:,2]
Bxyz = xyz[:,1]+xyz[:,2]
Cxyz = xyz[:,2]
axes[1].scatter(Axyz, Bxyz, c=Cxyz, cmap='viridis', s=12)
axes[1].set_xlabel('a=x+y+z'); axes[1].set_ylabel('b=y+z'); axes[1].set_title('差分代换参数化排序锥 a≥b≥c')
plt.colorbar(ax:=axes[1].collections[0], ax=axes[1], fraction=0.046, label='c=z')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_02_diff_substitution.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
