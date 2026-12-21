"""验证 DoWhy 的核心：后门调整公式的识别力与反驳检验。

依据 py-why/dowhy 的 backdoor.py / auto_identifier.py：
后门调整 P(y|do(t)) = Σ_w P(y|t,w) P(w)，当 W 满足后门准则（阻断所有
T←U→Y 的混杂路径、不含 T 的后代）时，观测数据即可识别干预分布。
反驳检验（refutation）通过随机置换处理变量应使效应归零，检验估计稳健性。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(3)
N = 6000
# 结构方程：U 同时影响 T 和 Y（混杂）；W 是满足后门准则的协变量
U = np.random.randn(N)                       # 未观测混杂，但被 W 代理
W = U + 0.5 * np.random.randn(N)             # W 捕获了 U
T = (0.8 * W + 0.6 * np.random.randn(N) > 0).astype(int)   # 处理
Y = 2.0 * T + 1.5 * U + 0.5 * W + np.random.randn(N)       # 真实因果效应 = 2.0

naive = Y[T == 1].mean() - Y[T == 0].mean()
print(f"真实因果效应 = 2.00")
print(f"朴素关联差 (未调整混杂) = {naive:.4f}  ← 被混杂高估")

# 后门调整：按 W 分层（近似），再对 P(W) 边缘化
def backdoor_adjust(T, Y, W, bins=12):
    edges = np.quantile(W, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.digitize(W, edges[1:-1]), 0, bins - 1)
    est = 0.0
    pw = np.bincount(idx, minlength=bins) / N
    for w in range(bins):
        mask = idx == w
        t1, t0 = Y[mask & (T == 1)], Y[mask & (T == 0)]
        if len(t1) > 5 and len(t0) > 5:
            est += pw[w] * (t1.mean() - t0.mean())
    return est

adjusted = backdoor_adjust(T, Y, W)
print(f"后门调整估计 = {adjusted:.4f}  ← 接近真值")

# 反驳检验：随机置换 T（保留边际分布），效应应塌向 0
perm_effects = []
for _ in range(40):
    Tp = np.random.permutation(T)
    perm_effects.append(backdoor_adjust(Tp, Y, W))
perm_effects = np.array(perm_effects)
print(f"置换检验: 均值 {perm_effects.mean():.4f}, 标准差 {perm_effects.std():.4f} (应含真值之外、塌向0)")
z_score = abs(adjusted - perm_effects.mean()) / perm_effects.std()
print(f"估计值的置换 z 分数 = {z_score:.2f} (远大于2说明效应真实)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
ax = axes[0]
bars = ax.bar(['真值', '朴素关联', '后门调整'], [2.0, naive, adjusted],
              color=['#2c3e50', '#e74c3c', '#27ae60'], alpha=0.85)
ax.axhline(2.0, color='k', ls='--', lw=1)
for b, v in zip(bars, [2.0, naive, adjusted]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f'{v:.2f}', ha='center', fontsize=10)
ax.set_ylabel('因果效应估计'); ax.set_title('后门调整消除混杂偏倚'); ax.grid(alpha=0.3, axis='y')

ax = axes[1]
ax.hist(perm_effects, bins=15, color='#95a5a6', alpha=0.8, edgecolor='white')
ax.axvline(adjusted, color='#27ae60', lw=2.5, label=f'真实估计 {adjusted:.2f}')
ax.axvline(0, color='k', ls='--')
ax.set_xlabel('置换后估计'); ax.set_title('反驳检验：置换分布塌向 0'); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_04_dowhy_backdoor_refutation.png', dpi=150)
plt.show()
