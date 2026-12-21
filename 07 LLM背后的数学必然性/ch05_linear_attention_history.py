"""
线性注意力简史：从 cumsum 到 DeltaNet 的“除旧迎新”
参考：苏剑林《线性注意力简史：从模仿、创新到反哺》
      https://spaces.ac.cn/archives/11033

标准 Softmax Attention 的平方复杂度来自 exp(QK^T) 的 n×n 矩阵。
去掉 exp 得到线性 Attention：
      O = (QK^T ⊙ M) V,
  其 Causal 形式可写成 RNN：
      o_t = S_t q_t,   S_t = S_{t-1} + v_t k_t^T.

线性 Attention 的状态是“无界累加”，长序列下旧信息被淹没。
DeltaNet 把更新改成 Delta Rule：
      S_t = S_{t-1} + (v_t - S_{t-1} k_t) k_t^T,
  等价于 U = (I + KK^T ⊙ M_-)^{-1} V，O = (QK^T ⊙ M) U。

运行：python ch05_linear_attention_history.py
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

T, d = 60, 16
Q = rng.standard_normal((T, d))
K = rng.standard_normal((T, d))
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.standard_normal((T, d)) / np.sqrt(d)
M = np.tril(np.ones((T, T)))
M_strict = np.tril(np.ones((T, T)), -1)

# 线性 Attention：矩阵形式与递归形式
O_lin = (Q @ K.T * M) @ V
S = np.zeros((d, d))
O_rec = np.zeros((T, d))
for t in range(T):
    S = S + np.outer(V[t], K[t])
    O_rec[t] = S @ Q[t]

# DeltaNet：U = (I + B)^{-1} V, O = (QK^T ⊙ M) U
B = (K @ K.T) * M_strict
U = np.linalg.solve(np.eye(T) + B, V)
O_delta = (Q @ K.T * M) @ U
S = np.zeros((d, d))
O_delta_rec = np.zeros((T, d))
for t in range(T):
    S = S + np.outer(V[t] - S @ K[t], K[t])
    O_delta_rec[t] = S @ Q[t]

print('=== 线性 Attention ===')
print(f'矩阵形式 vs 递归形式误差: {np.linalg.norm(O_lin - O_rec)/np.linalg.norm(O_lin):.2e}')
print('=== DeltaNet ===')
print(f'U 求解 vs 递归形式误差: {np.linalg.norm(O_delta - O_delta_rec)/np.linalg.norm(O_delta):.2e}')

# 状态范数与旧 token 重建
S_lin, S_delta = np.zeros((d, d)), np.zeros((d, d))
norm_lin, norm_delta = [], []
rec_lin, rec_delta = [], []
for t in range(T):
    S_lin = S_lin + np.outer(V[t], K[t])
    S_delta = S_delta + np.outer(V[t] - S_delta @ K[t], K[t])
    norm_lin.append(np.linalg.norm(S_lin))
    norm_delta.append(np.linalg.norm(S_delta))
    rec_lin.append(np.linalg.norm(S_lin @ K[0] - V[0]))
    rec_delta.append(np.linalg.norm(S_delta @ K[0] - V[0]))

print(f'\n末步状态范数：线性 {norm_lin[-1]:.3f}，Delta {norm_delta[-1]:.3f}')
print(f'末步重建第 1 个 token：线性误差 {rec_lin[-1]:.3f}，Delta 误差 {rec_delta[-1]:.3f}')

# 全体历史 token 的平均重建误差
err_lin_all = np.mean([np.linalg.norm(S_lin @ K[j] - V[j]) for j in range(T)])
err_delta_all = np.mean([np.linalg.norm(S_delta @ K[j] - V[j]) for j in range(T)])
print(f'末步重建全体 token 的平均误差：线性 {err_lin_all:.3f}，Delta {err_delta_all:.3f}')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(norm_lin, label='线性 Attention：$S_t=S_{t-1}+v_tk_t^T$')
ax.plot(norm_delta, label='DeltaNet：$S_t=S_{t-1}+(v_t-S_{t-1}k_t)k_t^T$')
ax.set_xlabel('token 位置 t')
ax.set_ylabel(r'$\|S_t\|_F$')
ax.set_title('状态范数：无界累加 vs Delta 修正')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.semilogy(np.array(rec_lin) + 1e-12, label='线性 Attention')
ax.semilogy(np.array(rec_delta) + 1e-12, label='DeltaNet')
ax.set_xlabel('token 位置 t')
ax.set_ylabel(r'$\|S_t k_1 - v_1\|$')
ax.set_title('旧 token 的可恢复性（越小越好）')
ax.legend()
ax.grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_07_05_linear_attention_history.png', dpi=150)
print('\n图已保存：fig_07_05_linear_attention_history.png')
