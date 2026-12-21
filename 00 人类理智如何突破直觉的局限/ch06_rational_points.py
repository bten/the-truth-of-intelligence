# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：有理点、割线法与士数
复现 archives/2972/2996/3008 的核心：
1) 圆 x²+y²=1 上固定有理点 (-1,0)，过它作斜率 t 的直线，另一交点必为有理点：
   (x,y)=((1−t²)/(1+t²), 2t/(1+t²))——用有理斜率参数化全部有理点。
2) 割线法生效的原因：有理系数三次方程有两有理根则第三根必有理（韦达）。
3) 士数：1729=1³+12³=9³+10³，能用两种方式表示为立方和的最小正整数。
数值验证：对有理斜率 t 生成的点验证落在单位圆上且坐标为有理数；搜索士数。
"""
import os
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 1) 圆的有理点参数化（用 Fraction 保证有理） ---
def rational_point(t):
    t = Fraction(t)
    x = (1 - t*t)/(1 + t*t)
    y = 2*t/(1 + t*t)
    return x, y

print("=" * 62)
print("单位圆有理点参数化 (x,y)=((1−t²)/(1+t²), 2t/(1+t²))：")
for t in [Fraction(0), Fraction(1,2), Fraction(3,4), Fraction(2), Fraction(5,3)]:
    x, y = rational_point(t)
    on_circle = (x*x + y*y) == 1
    print("  t=%-6s → (%s, %s)  在圆上=%s" % (t, x, y, on_circle))

# 验证全部为有理数（Fraction 分母非1即说明是分数）
all_rational = all(isinstance(v, Fraction) for t in [Fraction(1,2), Fraction(3,4)] for v in rational_point(t))
print("  坐标为有理数（Fraction 精确表示）=", all_rational)

# --- 2) 割线法的韦达原理：三次方程两根有理 → 第三根有理 ---
# 例：(x-1)(x-2)(x-r)=0 展开，系数有理 ⟺ r 有理
import sympy as sp
x = sp.symbols('x')
r = sp.Rational(5, 3)
poly = sp.expand((x-1)*(x-2)*(x-r))
# 已知两根 1,2：用韦达定理——三根之和 = -(-14/3)/1 = 14/3
sum_roots = -sp.Poly(poly, x).all_coeffs()[1]/sp.Poly(poly, x).all_coeffs()[0]
third = sp.simplify(sum_roots - 1 - 2)
print("=" * 62)
print("韦达原理：三次方程 %s" % poly)
print("  三根之和 =", sum_roots, "已知两根 1,2 有理 → 第三根 =", third, "（必为有理）")

# --- 3) 士数搜索：能用两种方式表示为两立方和的最小正整数 ---
LIM = 2000
cubes = [i**3 for i in range(1, 20)]
sums = {}
for i in range(1, 20):
    for j in range(i, 20):
        s = cubes[i-1] + cubes[j-1]
        if s <= LIM:
            sums.setdefault(s, []).append((i, j))
cab = {s: v for s, v in sums.items() if len(v) >= 2}
print("=" * 62)
print("士数（≤%d，两种立方和表示）：" % LIM)
for s in sorted(cab)[:5]:
    print("  %d = %s" % (s, " = ".join("%d³+%d³" % p for p in cab[s][:2])))
print("  1729 = 1³+12³ = 9³+10³ →", 1729 in cab)

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
# (a) 有理点参数化
th = np.linspace(0, 2*np.pi, 300)
axes[0].plot(np.cos(th), np.sin(th), 'k-', lw=1)
tt = np.linspace(-8, 8, 60)
xs = [(1-t*t)/(1+t*t) for t in tt]
ys = [2*t/(1+t*t) for t in tt]
axes[0].scatter(xs, ys, c=np.abs(tt), cmap='viridis', s=20, zorder=3)
axes[0].scatter([-1], [0], c='r', s=60, zorder=4, label='基点 (−1,0)')
axes[0].set_aspect('equal'); axes[0].legend(fontsize=8); axes[0].set_title('斜率 t 参数化圆上有理点')

# (b) 士数：立方和表示
cabs = sorted(cab)[:8]
axes[1].bar(range(len(cabs)), cabs, color='tab:orange')
axes[1].axhline(1729, color='r', ls='--', lw=1, label='1729')
axes[1].set_xticks(range(len(cabs))); axes[1].set_xticklabels(cabs, rotation=30, fontsize=8)
axes[1].set_ylabel('最小值'); axes[1].legend(fontsize=8); axes[1].set_title('可作两种立方和表示的士数')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_rational_points.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
