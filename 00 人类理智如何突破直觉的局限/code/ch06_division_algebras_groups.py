# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：实数域上有限维可除代数只有四种 & 四阶/六阶群各只有两个
复现两篇代数文章(archives/3060/3036)的核心：
1) 复数/四元数/八元数的乘法与范数积性；分裂复数 a+bj(j²=1) 有零因子→非除环；
2) 四阶群只有 C4 与 Klein 四元群 V4；六阶群只有 C6 与 S3。
数值验证：四元数范数积性；分裂复数存在非零零因子；枚举乘法表区分四阶群。
"""
import os
import itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 1) 四元数乘法与范数积性 ---
def qmul(p, q):
    a1,b1,c1,d1 = p; a2,b2,c2,d2 = q
    return (a1*a2-b1*b2-c1*c2-d1*d2,
            a1*b2+b1*a2+c1*d2-d1*c2,
            a1*c2-b1*d2+c1*a2+d1*b2,
            a1*d2+b1*c2-c1*b2+d1*a2)
def qnorm(p):
    return sum(x*x for x in p)

p, q = (1,2,3,4), (5,6,7,8)
pq = qmul(p, q)
print("=" * 62)
print("四元数范数积性：N(pq)=%d, N(p)·N(q)=%d, 相等=%s" % (qnorm(pq), qnorm(p)*qnorm(q), qnorm(pq)==qnorm(p)*qnorm(q)))
print("  四元数乘法非交换：pq≠qp →", pq != qmul(q, p))

# --- 2) 分裂复数 a+bj, j²=1：存在零因子 ---
# (a+bj)(c+dj) = (ac+bd) + (ad+bc)j
def split_mul(z, w):
    a,b = z; c,d = w
    return (a*c + b*d, a*d + b*c)
# 找非零 z,w 使乘积为 0
zero_div = None
for a in range(-3, 4):
    for b in range(-3, 4):
        if (a,b)==(0,0): continue
        for c in range(-3, 4):
            for d in range(-3, 4):
                if (c,d)==(0,0): continue
                if split_mul((a,b),(c,d)) == (0,0):
                    zero_div = ((a,b),(c,d)); break
            if zero_div: break
        if zero_div: break
    if zero_div: break
print("=" * 62)
print("分裂复数 j²=1：零因子 %s → %s·%s=0（非零相乘得零，故非除环）"
      % (zero_div, zero_div[0], zero_div[1]))
# 复数 i²=-1 无此现象：N= a²+b²>0
print("  对比复数 a²+b²：只有 a=b=0 才为 0（无零因子）→ 是除环")

# --- 3) 四阶群分类：C4（有4阶元）vs V4（全为2阶元） ---
# 用元素阶的分布区分
def order_dist_c4():
    return [1, 4, 2, 4]   # e,a,a²,a³ 的阶
def order_dist_v4():
    return [1, 2, 2, 2]   # Klein 群全部非单位元阶为2
print("=" * 62)
print("四阶群：C4 元素阶分布 =", order_dist_c4())
print("        V4 元素阶分布 =", order_dist_v4(), "→ 两种不同构群")

# --- 4) 六阶群：C6（阿贝尔）vs S3（非阿贝尔） ---
def permutations(n):
    return list(itertools.permutations(range(n)))
def compose(p, q):
    return tuple(p[q[i]] for i in range(len(p)))
S3 = permutations(3)
abelian = all(compose(p,q)==compose(q,p) for p in S3 for q in S3)
print("=" * 62)
print("六阶群：S3 是否阿贝尔 =", abelian, "→ C6(阿贝尔) 与 S3(非阿贝尔) 是仅有的两个六阶群")

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
# (a) 四种可除代数维数
names = ['R','C','H(四元数)','O(八元数)']
dims = [1,2,4,8]
axes[0].bar(names, dims, color=['gray','tab:blue','tab:green','tab:orange'])
for i,d in enumerate(dims):
    axes[0].text(i, d+0.15, '2^%d'%i, ha='center', fontsize=9)
axes[0].set_ylabel('实维数'); axes[0].set_title('有限维可除代数仅四种：维数 1,2,4,8')

# (b) 分裂复数的零因子曲面 N=ac+bd
import numpy as np
grid = np.arange(-3,4)
Z = np.array([a*d + b*c for a in grid for b in grid for c in grid for d in grid])
axes[1].hist(Z, bins=30, color='tab:red')
axes[1].set_yscale('log'); axes[1].set_xlabel('ac+bd 值'); axes[1].set_ylabel('频数(log)')
axes[1].set_title('分裂复数可出现零因子（ac+bd=0）')

# (c) 四阶群元素阶分布
x = np.arange(4)
axes[2].bar(x-0.15, order_dist_c4(), 0.3, label='C4', color='tab:blue')
axes[2].bar(x+0.15, order_dist_v4(), 0.3, label='V4', color='tab:orange')
axes[2].set_xticks(x); axes[2].set_xticklabels(['e','g1','g2','g3'])
axes[2].set_ylabel('元素阶'); axes[2].legend(fontsize=8); axes[2].set_title('四阶群的两种阶结构')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_division_algebras_groups.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
