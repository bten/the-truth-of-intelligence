# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：海伦公式的对称物理推导（量纲+对称+无穷小直角三角形）
复现科学空间《海伦公式的一个别致的物理推导》(archives/3252) 的构造链：
  量纲(长度²) + 对称 + S=0 当 a+b=c  =>  (a+b-c)(b+c-a)(c+a-b) 乘 (a+b+c) 开根
  用无穷小直角三角形(c≈a+b²/2a) 定出系数 1/4
  S = (1/4)√[(a+b+c)(a+b-c)(b+c-a)(c+a-b)] = √[p(p-a)(p-b)(p-c)]
数值验证：构造式与标准海伦公式、与坐标叉积面积三者一致。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3252)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def heron_construct(a, b, c):
    return 0.25*np.sqrt((a+b+c)*(a+b-c)*(b+c-a)*(c+a-b))

def heron_standard(a, b, c):
    p = (a+b+c)/2
    return np.sqrt(p*(p-a)*(p-b)*(p-c))

def coord_area(a, b, c):
    """把边 a 放在 x 轴，用余弦定理求第三点坐标再叉积"""
    x = (a*a + c*c - b*b)/(2*a)
    y2 = c*c - x*x
    if y2 < 0: return 0.0
    return 0.5*a*np.sqrt(y2)

print("=" * 60)
print("三边 (a,b,c)      构造式         海伦标准式     坐标叉积")
tests = [(3, 4, 5), (5, 5, 6), (2, 3, 4), (7, 8, 9), (13, 14, 15)]
for a, b, c in tests:
    s1, s2, s3 = heron_construct(a, b, c), heron_standard(a, b, c), coord_area(a, b, c)
    print("  (%2d,%2d,%2d)  %10.6f  %10.6f  %10.6f" % (a, b, c, s1, s2, s3))

# 无穷小直角三角形定系数：b很小，c≈a，S≈(1/2)ab
print("=" * 60)
a = 5.0
for b in [0.1, 0.01, 0.001]:
    c = np.sqrt(a*a + b*b)
    approx_with_quarter = heron_construct(a, b, c)
    print("  b=%.3f  构造式=%.8f  真值 ab/2=%.8f  比值=%.6f" % (b, approx_with_quarter, a*b/2, approx_with_quarter/(a*b/2)))

# 退化情形 a+b=c -> 面积 0
print("=" * 60)
print("退化 a+b=c 时构造式 = %.2e（应为 0）" % heron_construct(3, 4, 7))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
labels = ['(3,4,5)', '(5,5,6)', '(2,3,4)', '(7,8,9)', '(13,14,15)']
v1 = [heron_construct(*t) for t in tests]
v2 = [coord_area(*t) for t in tests]
x = np.arange(len(labels))
axes[0].bar(x-0.2, v1, 0.4, label='构造式')
axes[0].bar(x+0.2, v2, 0.4, label='坐标叉积')
axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=20); axes[0].legend()
axes[0].set_title('三种途径面积一致')
bvals = np.array([0.2, 0.1, 0.05, 0.02, 0.01])
ratio = np.array([heron_construct(a, bv, np.sqrt(a*a+bv*bv))/(a*bv/2) for bv in bvals])
axes[1].plot(bvals, ratio, 'o-')
axes[1].axhline(1, color='r', ls='--')
axes[1].set_xscale('log'); axes[1].set_title(r'$b\to0$ 构造式 $\to ab/2$')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_02_heron_construction.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
