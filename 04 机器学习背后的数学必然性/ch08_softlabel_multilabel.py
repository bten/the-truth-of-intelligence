# -*- coding: utf-8 -*-
"""
多标签“Softmax+交叉熵”的软标签版本
  硬标签： L = log(1 + sum_neg e^{s}) + log(1 + sum_pos e^{-s})
  软标签： L = log(1 + sum_i t_i e^{-s_i}) + log(1 + sum_i (1-t_i) e^{s_i})
  最优点满足 t_i e^{-s_i} = (1-t_i) e^{s_i}，即 t_i = sigmoid(2 s_i)。
  本脚本验证：该点梯度为零、log 内加 log t 的等价实现、极端 mask 的数值陷阱。

参考：苏剑林《多标签“Softmax+交叉熵”的软标签版本》
      https://spaces.ac.cn/archives/9064

运行：python ch08_softlabel_multilabel.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(9064)


def loss_soft(s, t):
    """软标签多标签损失：log(1+sum t e^{-s}) + log(1+sum (1-t) e^{s})。"""
    pos = np.log1p(np.sum(t * np.exp(-s)))
    neg = np.log1p(np.sum((1 - t) * np.exp(s)))
    return pos + neg


def grad_soft(s, t):
    """解析梯度：-t e^{-s}/(1+sum t e^{-s}) + (1-t) e^{s}/(1+sum (1-t) e^{s})。"""
    return (-t * np.exp(-s) / (1 + np.sum(t * np.exp(-s)))
            + (1 - t) * np.exp(s) / (1 + np.sum((1 - t) * np.exp(s))))


t = rng.uniform(0.05, 0.95, 12)
s_opt = 0.5 * (np.log(t) - np.log1p(-t))         # 0.5 * logit(t)
print('取 s = 0.5*logit(t)：梯度最大绝对值 = %.3e' % np.abs(grad_soft(s_opt, t)).max())
print('该点损失 = %.6f；t 与 sigmoid(2s) 的最大偏差 = %.3e'
      % (loss_soft(s_opt, t), np.abs(t - 1 / (1 + np.exp(-2 * s_opt))).max()))

# log 内加 log t 的等价实现，与直接写法逐位一致
def logsumexp(v):
    mx = np.max(v)
    return mx + np.log(np.sum(np.exp(v - mx)))


s = rng.normal(size=12)
with np.errstate(divide='ignore'):
    alt = (np.logaddexp(0.0, logsumexp(np.log(t) - s))
           + np.logaddexp(0.0, logsumexp(np.log1p(-t) + s)))
print('log 内加 log t 的写法与直接写法的差 = %.3e' % abs(alt - loss_soft(s, t)))

# 极端 mask：s=-1e7 表示屏蔽，t=0 但被 clip 到 1e-7，会导致溢出
eps = 1e-7
s_mask, t_mask = -1e7, 0.0
with np.errstate(over='ignore'):
    leak = np.exp(-s_mask + np.log(eps))
fixed = 0.0 if t_mask < eps else np.exp(-s_mask + np.log(t_mask))
print('被 mask 的位置：clip 后泄漏项 = %s，按规则硬置 0 后 = %.1f'
      % ('inf' if not np.isfinite(leak) else '%.3e' % leak, fixed))

# 单元素损失曲线，最优点在 0.5*logit(t) 而非 logit(t)
t0 = 0.8
grid = np.linspace(-3, 4, 400)
curve = np.array([np.log1p(t0 * np.exp(-v)) + np.log1p((1 - t0) * np.exp(v))
                  for v in grid])
s_star = 0.5 * (np.log(t0) - np.log1p(-t0))
print('t=0.8：损失最小点 s* = %.4f（logit(t0) = %.4f）' % (s_star, np.log(t0 / (1 - t0))))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ss = np.linspace(-4, 4, 200)
ax[0].plot(ss, 1 / (1 + np.exp(-2 * ss)), label=r'正确恢复：$\sigma(2s)$')
ax[0].plot(ss, 1 / (1 + np.exp(-ss)), '--', label=r'直觉写法：$\sigma(s)$')
ax[0].scatter([s_star], [t0], color='red', zorder=5, label='t=0.8 时的解')
ax[0].set_xlabel('打分 s')
ax[0].set_ylabel('概率 t')
ax[0].set_title('软标签下的正确激活是 sigmoid(2s)')
ax[0].legend()
ax[0].grid(alpha=0.3)

ax[1].plot(grid, curve, label='软标签损失 L(s)')
ax[1].axvline(s_star, color='red', ls='--', label='最小点 s*=%.3f' % s_star)
ax[1].axvline(np.log(t0 / (1 - t0)), color='gray', ls=':',
              label='logit(t)=%.3f' % np.log(t0 / (1 - t0)))
ax[1].set_xlabel('打分 s')
ax[1].set_ylabel('损失')
ax[1].set_title('一阶截断保留了可解析的最小点')
ax[1].legend()
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_08_softlabel.png', dpi=130)
print('已保存 fig_04_08_softlabel.png')
