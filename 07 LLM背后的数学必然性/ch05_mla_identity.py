"""
MLA 好在哪里（下）：训练时的 MHA 与解码时的 MQA 是同一套权重
参考：苏剑林《Transformer升级之路：21、MLA好在哪里?（下）》
      https://spaces.ac.cn/archives/11111

核心恒等式（NoPE）：
  q_i·k_j = (x_i W_q)·(c_j W_k) = (x_i W_q W_k^T)·c_j
  所以把 W_k 吸收进 Q 后，训练阶段的 MHA 在解码阶段等价于
  “head_dims = KV Cache 大小、K=V=c 的 MQA”。

  Decoding:
      q'_h = x W_q,h W_k,h^T,   k = v = c = x W_c,
      o_h = softmax(q'_h c^T) c,   out = concat_h(o_h W_v,h) W_o.

本脚本数值验证该等价性，并比较 MHA/GQA/MQA/MLA 的 KV Cache 大小。

运行：python ch05_mla_identity.py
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


def softmax(Z):
    Z = Z - Z.max(axis=-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


T, d = 24, 64
dc, h, dk, dv = 32, 4, 16, 16

X = rng.standard_normal((T, d))
Wc = rng.standard_normal((d, dc)) / np.sqrt(d)
C = X @ Wc  # KV Cache 的共享低秩表示
Wq = [rng.standard_normal((d, dk)) / np.sqrt(d) for _ in range(h)]
Wk = [rng.standard_normal((dc, dk)) / np.sqrt(dc) for _ in range(h)]
Wv = [rng.standard_normal((dc, dv)) / np.sqrt(dc) for _ in range(h)]
Wo = rng.standard_normal((h * dv, d)) / np.sqrt(h * dv)

# 训练 / Prefill：MHA
train_heads = []
for s in range(h):
    Q = X @ Wq[s]
    K = C @ Wk[s]
    V = C @ Wv[s]
    A = softmax(Q @ K.T)
    train_heads.append(A @ V)
train_out = np.concatenate(train_heads, axis=1) @ Wo

# 解码：K=V=C 的 MQA，Wk 吸收进 Q
decode_heads = []
for s in range(h):
    Qp = X @ Wq[s] @ Wk[s].T       # d x dc
    A = softmax(Qp @ C.T)          # T x T
    O = A @ C                      # T x dc
    decode_heads.append(O @ Wv[s])  # T x dv
decode_out = np.concatenate(decode_heads, axis=1) @ Wo

err = np.linalg.norm(train_out - decode_out) / np.linalg.norm(train_out)
print('=== MLA 训练/解码等价性 ===')
print(f'||out_train - out_decode|| / ||out_train|| = {err:.2e}')

# KV Cache 大小对比（每 token 的元素数）
cache = {
    'MHA': h * 2 * dk,
    'GQA(2组)': 2 * 2 * dk,
    'MQA': 2 * dk,
    'MLA': dc,
}
print('\n=== 每 token KV Cache 大小 ===')
for k, v in cache.items():
    print(f'{k:>8}: {v}')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
names = list(cache.keys())
vals = list(cache.values())
ax.bar(names, vals, color=['tab:gray', 'tab:orange', 'tab:green', 'tab:blue'])
ax.set_ylabel('每 token KV Cache 元素数')
ax.set_title('MLA 用低秩 c 同时充当 K 与 V')
ax.grid(alpha=0.3, axis='y')

ax = axes[1]
ax.imshow(np.abs(train_out - decode_out), aspect='auto', cmap='viridis')
ax.set_title(f'两种计算的输出差（相对误差 {err:.1e}）')
ax.set_xlabel('输出维度')
ax.set_ylabel('Token')
plt.colorbar(ax.images[0], ax=ax)

plt.tight_layout()
plt.savefig('fig_07_05_mla_identity.png', dpi=150)
print('\n图已保存：fig_07_05_mla_identity.png')
