# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：费马大定理的 n=4 情形——高斯整数与无限递降
复现《从费马大定理谈起》系列(archives/2805-2858)的核心论证：
1) 勾股数通解：互质解 a=2mn, b=m²-n², c=m²+n²；
2) 高斯整数范数 N(a+bi)=a²+b² 的积性，唯一分解整环；
3) 用无限递降证明 x⁴+y⁴=z² 无全不为零整数解，从而 x⁴+y⁴=z⁴ 无解。
数值验证：枚举互质勾股数组核对参数化；对 z²=x⁴+y⁴ 做大规模搜索确认无解。
"""
import os
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def pythagorean(m, n):
    """互质勾股数参数化（m>n, 一奇一偶, gcd=1）"""
    return (2*m*n, m*m - n*n, m*m + n*n)


# --- 1) 勾股数参数化验证 ---
triples = []
for m in range(2, 30):
    for n in range(1, m):
        if (m-n) % 2 == 1 and math.gcd(m, n) == 1:
            a, b, c = pythagorean(m, n)
            if a*a + b*b == c*c:
                triples.append((a, b, c))
print("=" * 62)
print("互质勾股数参数化：验证 %d 组均满足 a²+b²=c²" % len(triples))
for t in triples[:6]:
    print("  (m,n) -> (%3d,%3d,%3d)  gcd=%d" % (t[0], t[1], t[2], math.gcd(math.gcd(t[0], t[1]), t[2])))

# --- 2) 高斯整数范数积性 N(zw)=N(z)N(w) ---
def gnorm(a, b):
    return a*a + b*b

def gmul(z, w):
    a, b = z; c, d = w
    return (a*c - b*d, a*d + b*c)

z, w = (3, 4), (1, 2)   # z=3+4i, w=1+2i
zw = gmul(z, w)
lhs = gnorm(*zw)
rhs = gnorm(*z) * gnorm(*w)
print("=" * 62)
print("高斯整数范数积性：N((3+4i)(1+2i))=%d, N(3+4i)·N(1+2i)=%d, 相等=%s" % (lhs, rhs, lhs == rhs))
print("  z·w = %d+%di" % zw)

# --- 3) x⁴+y⁴=z² 无解：大范围搜索 ---
sols = []
LIM = 400
fourths = {x**4: x for x in range(1, LIM)}
for x in range(1, LIM):
    for y in range(x, LIM):
        s = x**4 + y**4
        z = math.isqrt(s)
        if z*z == s:
            sols.append((x, y, z))
print("=" * 62)
print("x⁴+y⁴=z² 在 1≤x≤y<%d 中解的个数：%d（费马断言应为 0）" % (LIM, len(sols)))

# 模 16 的必要条件：四次方 ≡ 0 或 1 (mod 16)
res4 = sorted({pow(x, 4, 16) for x in range(16)})
print("四次方模16 的可能取值：", res4, " → x⁴+y⁴ ≡ 0,1,2 (mod16)")

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
# (a) 勾股数散点
cs = [t[2] for t in triples]
axes[0].scatter(range(len(triples)), cs, c='tab:blue', s=22)
axes[0].set_xlabel('互质解序号'); axes[0].set_ylabel('斜边 c')
axes[0].set_title('勾股数参数化 a=2mn,b=m²−n²,c=m²+n²')

# (b) 高斯整数格点范数（费马平方和：能表为两平方和的数）
grid = []
for a in range(-12, 13):
    for b in range(-12, 13):
        if (a, b) != (0, 0):
            grid.append((a, b, gnorm(a, b)))
Ax = [g[0] for g in grid]; Ay = [g[1] for g in grid]; AN = [g[2] for g in grid]
sc = axes[1].scatter(Ax, Ay, c=AN, cmap='viridis', s=14)
axes[1].axhline(0, color='k', lw=0.5); axes[1].axvline(0, color='k', lw=0.5)
axes[1].set_xlabel('Re'); axes[1].set_ylabel('Im'); axes[1].set_aspect('equal')
axes[1].set_title('高斯整数格点 N=a²+b²')
plt.colorbar(sc, ax=axes[1], fraction=0.046)

# (c) 四次方与平方的模16分布
axes[2].hist([pow(x, 4, 16) for x in range(200)], bins=16, range=(0, 16), color='tab:green')
axes[2].set_xlabel('x⁴ mod 16'); axes[2].set_ylabel('频数')
axes[2].set_title('四次方模16 只能取 0 或 1')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_fermat_gaussian.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
