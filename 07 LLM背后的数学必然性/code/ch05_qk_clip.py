"""
QK-Clip：用 MaxLogit 直接约束 Q、K 的谱范数
参考：苏剑林《QK-Clip：让Muon在Scaleup之路上更进一步》
      https://spaces.ac.cn/archives/11126

背景：
      S_max = max_{i,j} q_i·k_j,   |q_i·k_j| <= ||q_i|| ||k_j|| <= ||x_i|| ||x_j|| ||W_q|| ||W_k||.
  MaxLogit 爆炸意味着 ||W_q|| 或 ||W_k|| 在变大。间接手段（降 LR、增大 WD、QK-Norm）
  要么损失效果，要么不兼容 MLA。QK-Clip 直接以 S_max 为信号：

      若 S_max > τ：  W_q, W_k <- W_q, W_k * sqrt(τ / S_max)

  对 MLA 的 qr/kr 共享部分，只 Clip qr（乘 τ/S_max），避免“殃及池鱼”。

运行：python ch05_qk_clip.py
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

rng = np.random.default_rng(0)

H, T, D = 8, 64, 32
TAU = 100.0
EXPLODE_HEAD = 3
X = rng.standard_normal((T, D))
Wq = [rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(H)]
Wk = [rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(H)]


def max_logits():
    out = []
    for h in range(H):
        Q = X @ Wq[h]
        K = X @ Wk[h]
        out.append(np.max(Q @ K.T))
    return np.array(out)


def clip_head(h, smax, tau=TAU):
    if smax <= tau:
        return 1.0
    gamma = np.sqrt(tau / smax)
    Wq[h] *= gamma
    Wk[h] *= gamma
    return gamma


steps = 40
hist_perhead_max = []
hist_global_max = []
hist_normal_scale = []
hist_global_normal_scale = []

for t in range(steps):
    # 只有一个 Head 的权重持续增长，模拟 MaxLogit 爆炸
    Wq[EXPLODE_HEAD] *= 1.12
    Wk[EXPLODE_HEAD] *= 1.12

    smax = max_logits()

    # Per-Head QK-Clip
    scales = np.array([clip_head(h, smax[h]) for h in range(H)])
    hist_perhead_max.append(max_logits().max())
    hist_normal_scale.append(scales[(EXPLODE_HEAD + 1) % H])

    # 全局 QK-Clip（所有 Head 用同一个比例）
    g = np.sqrt(TAU / smax.max()) if smax.max() > TAU else 1.0
    for h in range(H):
        Wq[h] *= g
        Wk[h] *= g
    hist_global_max.append(max_logits().max())
    hist_global_normal_scale.append(g)

# 还原到最后一轮前，重新做一次对比
Wq = [rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(H)]
Wk = [rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(H)]
for _ in range(20):
    Wq[EXPLODE_HEAD] *= 1.12
    Wk[EXPLODE_HEAD] *= 1.12
smax = max_logits()
per_scales = np.array([np.sqrt(TAU / s) if s > TAU else 1.0 for s in smax])
global_scale = np.sqrt(TAU / smax.max()) if smax.max() > TAU else 1.0

print('=== QK-Clip ===')
print(f'裁剪前各 Head MaxLogit: {np.round(smax, 1)}')
print(f'Per-Head 缩放因子:      {np.round(per_scales, 3)}')
print(f'全局共用缩放因子:       {global_scale:.3f}')
print(f'Per-Head 裁剪后最大 Logit: '
      f'{np.max(smax * per_scales ** 2):.2f}（阈值 {TAU}）')
print(f'全局裁剪后正常 Head 也被缩小到 {global_scale**2:.2%}，Per-Head 正常 Head 保持 100%')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(hist_perhead_max, 'o-', label='Per-Head Clip 后')
ax.plot(hist_global_max, 's--', label='全局 Clip 后')
ax.axhline(TAU, color='tab:red', ls=':', label=r'阈值 $\tau$')
ax.set_xlabel('训练步')
ax.set_ylabel('全局最大 Logit')
ax.set_title('QK-Clip 把 MaxLogit 压在阈值附近')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
x = np.arange(H)
ax.bar(x - 0.2, per_scales, width=0.4, label='Per-Head')
ax.bar(x + 0.2, np.full(H, global_scale), width=0.4, label='全局')
ax.set_xticks(x)
ax.set_xlabel('Head 编号')
ax.set_ylabel('缩放因子')
ax.set_title('Per-Head 避免“殃及池鱼”')
ax.legend()
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_07_05_qk_clip.png', dpi=150)
print('\n图已保存：fig_07_05_qk_clip.png')
