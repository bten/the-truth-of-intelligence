"""
n个正态随机数的最大值的渐近估计
参考：苏剑林《n个正态随机数的最大值的渐近估计》
      https://spaces.ac.cn/archives/11390

结论：
  E[z_max] ~ sqrt(2 log n) ~ sqrt(2 log(n/sqrt(2*pi))).
三个证明：
  1) Jensen + 指数矩：E[z_max] <= log n / t + t/2，取 t=sqrt(2 log n)。
  2) 精确 CDF：P(z_max<=z)=Phi(z)^n，密度 n Phi^{n-1} p，
     拉普拉斯近似求众数 z*，渐近解得 sqrt(2 log(n/sqrt(2*pi)))。
  3) 逆 CDF 采样：E[z_max] ~= Phi^{-1}(n/(n+1))，同一方程。
应用：BF16 下 Attention 一行出现重复最大值的概率约 nu/128，nu~sqrt(2 log n)。

运行：python ch09_max_gaussian_asymptotics.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

RNG = np.random.default_rng(0)
ns = np.array([16, 64, 256, 1024, 4096, 16384])
MC = 20000


def to_bf16(x):
    """float32 -> bfloat16（round-to-nearest-even），仍以 float32 存储。"""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.view(np.float32)


CHUNK = 256  # 分批仅改变内存占用，不改变每个 n 的采样总数
mc = []
a1, a2 = [], []
for n in ns:
    total = 0.0
    for start in range(0, MC, CHUNK):
        z = RNG.normal(size=(min(CHUNK, MC - start), n))
        total += float(z.max(axis=1).sum())
    mc.append(total / MC)
    a1.append(np.sqrt(2 * np.log(n)))
    a2.append(np.sqrt(2 * np.log(n / np.sqrt(2 * np.pi))))

mc = np.array(mc)
a1, a2 = np.array(a1), np.array(a2)

print('=== E[z_max] ===')
for n, m, x1, x2 in zip(ns, mc, a1, a2):
    print(f'  n={n:6d}: MC={m:.3f}, sqrt(2log n)={x1:.3f} '
          f'(相对误差 {abs(x1-m)/m:.2%}), 修正版={x2:.3f} (相对误差 {abs(x2-m)/m:.2%})')

# BF16 重复最大值概率
dup_ns = [128, 1024, 4096, 16384]
dup_mc, dup_th = [], []
for n in dup_ns:
    repeats = 0
    for start in range(0, MC, CHUNK):
        logits = RNG.normal(size=(min(CHUNK, MC - start), n))
        b = to_bf16(logits)
        repeats += int(np.count_nonzero((b == b.max(axis=1, keepdims=True)).sum(axis=1) > 1))
    dup_mc.append(repeats / MC)
    nu = np.sqrt(2 * np.log(n / np.sqrt(2 * np.pi)))
    dup_th.append(nu / 128)

print('=== BF16 重复最大值概率 ===')
for n, p, q in zip(dup_ns, dup_mc, dup_th):
    print(f'  n={n:6d}: 模拟={p:.5f}, 近似 nu/128={q:.5f}')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].semilogx(ns, mc, 'o-', label='蒙特卡洛')
axes[0].semilogx(ns, a1, 's--', label=r'$\sqrt{2\log n}$')
axes[0].semilogx(ns, a2, '^--', label=r'$\sqrt{2\log(n/\sqrt{2\pi})}$')
axes[0].set_xlabel('$n$')
axes[0].set_ylabel(r'$E[z_{\max}]$')
axes[0].set_title('(a) 两个渐近式都随 $n$ 收敛')
axes[0].legend()
axes[0].grid(alpha=0.3, which='both')

axes[1].loglog(dup_ns, dup_mc, 'o-', label='BF16 模拟')
axes[1].loglog(dup_ns, dup_th, 's--', label=r'$\nu/128$')
axes[1].set_xlabel('一行 Logits 数 $n$')
axes[1].set_ylabel('出现重复最大值的概率')
axes[1].set_title('(b) BF16 重复最大值概率随 $n$ 的变化')
axes[1].legend()
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_00_09_max_gaussian.png', dpi=150)
plt.close()
print('图片已保存: fig_00_09_max_gaussian.png')
