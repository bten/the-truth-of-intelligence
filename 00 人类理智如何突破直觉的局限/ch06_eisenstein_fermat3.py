# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：艾森斯坦整数与费马大定理 n=3
复现《从费马大定理谈起》(archives/2900/2910) 的核心结构：
艾森斯坦整数 Z[ω]，ω²+ω+1=0（三次单位根），范数 N(a+bω)=a²-ab+b²，
用 Z[ω] 中的唯一分解证明 x³+y³=z³ 无全不为零整数解（n=3）。
数值验证：范数积性 N(αβ)=N(α)N(β)；费马平方和定理 p=x²+y² ⟺ p≡1(mod4)；
n=3 方程的大范围搜索无解。
"""
import os
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ω² = -ω-1，用 (a,b) 表示 a+bω
def emul(z, w):
    a, b = z; c, d = w
    # (a+bω)(c+dω) = ac + (ad+bc)ω + bdω² = (ac-bd) + (ad+bc-bd)ω
    return (a*c - b*d, a*d + b*c - b*d)

def enorm(z):
    a, b = z
    return a*a - a*b + b*b

# --- 1) 艾森斯坦范数积性 ---
z, w = (3, 2), (1, 4)
zw = emul(z, w)
lhs, rhs = enorm(zw), enorm(z)*enorm(w)
print("=" * 62)
print("艾森斯坦范数积性：N((3+2ω)(1+4ω))=%d, N(3+2ω)·N(1+4ω)=%d, 相等=%s" % (lhs, rhs, lhs == rhs))
print("  乘积 = %d+%dω" % zw)

# --- 2) 费马平方和定理：p≡1(mod4) 可表为两平方和；p≡3(mod4) 不可 ---
def is_prime(n):
    if n < 2: return False
    return all(n % d for d in range(2, math.isqrt(n)+1))

primes = [p for p in range(3, 200) if is_prime(p)]
ok1 = ok3 = 0
bad = []
for p in primes:
    rep = None
    for x in range(1, math.isqrt(p)+1):
        y2 = p - x*x
        y = math.isqrt(y2)
        if y*y == y2:
            rep = (x, y); break
    if p % 4 == 1 and rep: ok1 += 1
    elif p % 4 == 3 and rep is None: ok3 += 1
    else: bad.append((p, p % 4, rep))
print("=" * 62)
print("费马平方和定理：p≡1(mod4) 可表两平方和 %d/%d；p≡3(mod4) 不可 %d/%d；反例 %s"
      % (ok1, sum(1 for p in primes if p % 4 == 1), ok3, sum(1 for p in primes if p % 4 == 3), bad))

# --- 3) n=3: x³+y³=z³ 大范围搜索 ---
sols = []
LIM = 500
cubes = {x**3: x for x in range(1, LIM)}
for x in range(1, LIM):
    for y in range(x, LIM):
        s = x**3 + y**3
        if s in cubes:
            sols.append((x, y, cubes[s]))
print("=" * 62)
print("x³+y³=z³ 在 1≤x≤y<%d 中解的个数：%d（费马断言应为 0）" % (LIM, len(sols)))

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
# (a) 艾森斯坦格点（六角格）范数
pts = []
for a in range(-9, 10):
    for b in range(-9, 10):
        if (a, b) != (0, 0):
            pts.append((a, b, enorm((a, b))))
# 用 ω = -1/2 + i√3/2 映射到平面
rx = [a - 0.5*b for a, b, _ in pts]
ry = [0.8660254*b for a, b, _ in pts]
rn = [n for _, _, n in pts]
sc = axes[0].scatter(rx, ry, c=rn, cmap='plasma', s=14)
axes[0].set_aspect('equal'); axes[0].set_title('艾森斯坦整数格点 N=a²−ab+b²')
plt.colorbar(sc, ax=axes[0], fraction=0.046)

# (b) 费马平方和：按 p mod 4 分类
p1 = [p for p in primes if p % 4 == 1]
p3 = [p for p in primes if p % 4 == 3]
axes[1].scatter(p1, [1]*len(p1), c='tab:red', label='p≡1(mod4): 可表', s=30)
axes[1].scatter(p3, [0]*len(p3), c='tab:blue', label='p≡3(mod4): 不可', s=30)
axes[1].set_yticks([0, 1]); axes[1].set_xlabel('素数 p'); axes[1].legend(fontsize=8)
axes[1].set_title('费马平方和定理')

# (c) n=3 搜索：x³+y³ 落点（看是否命中立方数）
xs = list(range(1, 90))
ys = [x**3 for x in xs]
axes[2].plot(xs, ys, 'k-', lw=1, label='z³')
sample = [(x, x**3 + (x+1)**3) for x in range(1, 60)]
axes[2].scatter([s[0] for s in sample], [s[1] for s in sample], s=10, c='tab:green', label='x³+(x+1)³')
axes[2].set_xlabel('x'); axes[2].set_ylabel('值'); axes[2].legend(fontsize=8)
axes[2].set_title('x³+y³ 不与立方数重合（n=3 无解）')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_eisenstein_fermat3.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
