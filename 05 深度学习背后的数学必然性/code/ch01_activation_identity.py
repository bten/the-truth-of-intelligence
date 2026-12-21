"""
ReLU / GeLU / Swish 的一个恒等式
参考：苏剑林《ReLU/GeLU/Swish的一个恒等式》
      https://spaces.ac.cn/archives/11233

结论：
  对任意奇函数 phi(x)，定义 f(x) = (phi(x)+1)x/2，则恒有
      x = f(x) - f(-x).
  特例：
      phi(x)=sign(x)          -> ReLU
      phi(x)=erf(x/sqrt 2)    -> GeLU
      phi(x)=tanh(x/2)        -> Swish (x*sigmoid(x))

矩阵形式：
      x = f([x,-x]) [1; -1],
  于是两层网络 [V,-V] f([U;-U] x) = V U x，可退化为一层线性变换，
  即这类激活让网络能自适应地调节“实际深度”。

运行：python ch01_activation_identity.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.special import erf

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)
x = np.linspace(-4, 4, 2001)

relu = lambda z: np.maximum(z, 0)
gelu = lambda z: 0.5 * z * (1 + erf(z / np.sqrt(2)))
swish = lambda z: z / (1 + np.exp(-z))

acts = {
    'ReLU': relu,
    'GeLU': gelu,
    'Swish': swish,
}

print('=== 恒等式 x = f(x) - f(-x) 的最大残差 ===')
residuals = {}
for name, f in acts.items():
    r = np.max(np.abs(x - (f(x) - f(-x))))
    residuals[name] = r
    print(f'{name:>6}: {r:.2e}')

# 一般结论：任意奇函数 phi
phi = lambda z: z ** 3
f_gen = lambda z: 0.5 * (phi(z) + 1) * z
r_gen = np.max(np.abs(x - (f_gen(x) - f_gen(-x))))
print(f'一般奇函数 phi(x)=x^3: {r_gen:.2e}')

# 两层退化为一层
d, h, o = 5, 7, 3
U = rng.standard_normal((h, d))
V = rng.standard_normal((o, h))
X = rng.standard_normal((d, 20))

for name, f in acts.items():
    A1 = np.vstack([U, -U])          # 2h x d
    A2 = np.hstack([V, -V])          # o x 2h
    hidden = f(A1 @ X)               # 2h x 20
    out_two = A2 @ hidden            # o x 20
    out_one = V @ U @ X
    err = np.max(np.abs(out_two - out_one))
    print(f'{name:>6} 两层 vs 一层最大误差: {err:.2e}')

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ax = axes[0]
for name, f in acts.items():
    ax.plot(x, f(x), label=name)
ax.set_xlim(-4, 4)
ax.set_title('三种激活函数')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
for name, f in acts.items():
    ax.semilogy(x, np.abs(f(x) - f(-x) - x) + 1e-18, label=name)
ax.set_title(r'恒等式残差 $|f(x)-f(-x)-x|$')
ax.set_xlabel('x')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[2]
labels = list(acts.keys()) + ['通用奇函数']
vals = list(residuals.values()) + [r_gen]
ax.bar(labels, vals)
ax.set_yscale('log')
ax.set_ylabel('最大绝对残差')
ax.set_title('数值验证：全部达到机器精度')
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_05_02_activation_identity.png', dpi=150)
print('\n图已保存：fig_05_02_activation_identity.png')
