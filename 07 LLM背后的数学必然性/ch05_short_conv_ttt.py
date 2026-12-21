"""
为什么线性注意力要加 Short Conv？
参考：苏剑林《为什么线性注意力要加Short Conv？》
      https://spaces.ac.cn/archives/11320

核心观点：
  新式线性 Attention 本质是 TTT（Test-Time Training）：
      S_t = S_{t-1} - eta * grad L(f(S_{t-1}; k_t), v_t),   o_t = f(S_t; q_t)
  它用“训练模型 ≈ 背诵训练集”来压缩 (k, v)。
  但 k, v 同源时（甚至 K=V），“自己预测自己”的最优解是恒等映射 S=I，
  模型什么也没记住。给 K 加 Short Conv（把 k_{t-1}, k_t 混合），
  等价于把训练目标从“预测自己”改成 NTP，于是即便 K=V 也能学出非平凡的 n-gram。

本脚本用 one-hot 循环 token 序列验证：
  - K=V（kernel_size=1）：状态收敛到单位阵，下一 token 预测只能“复制当前”；
  - K-ShortConv（kernel_size=2）：状态保持非平凡，下一 token 预测显著更好。

运行：python ch07_05_short_conv_ttt.py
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

K = 12          # 词表大小
D = K           # one-hot 维度
T = 240         # 序列长度
ETA = 0.6       # TTT 内层学习率
EPOCHS = 12

# 构造固定 bigram 序列：token_t -> token_{t+1} 是确定映射（单一 12-循环）
bigram_next = np.roll(np.arange(K), -1)  # t -> t+1 (mod K)
tokens = [0]
for _ in range(T):
    tokens.append(int(bigram_next[tokens[-1]]))
tokens = np.array(tokens)
X = np.eye(D)[tokens]  # T+1 x D


def run_ttt(kernel_size=1, eta=ETA, epochs=EPOCHS):
    S = np.zeros((D, D))
    hist_state, hist_next_acc = [], []
    for ep in range(epochs):
        for t in range(1, T):
            if kernel_size == 1:
                k = X[t]
                query = X[t]
            else:
                k = 0.5 * (X[t - 1] + X[t])   # Short Conv，kernel_size=2
                query = X[t]
            v = X[t]                           # K=V 时目标就是当前 token
            pred = S @ k
            grad = np.outer(pred - v, k)
            S = S - eta * grad
            if ep == epochs - 1:
                hist_state.append(np.linalg.norm(S - np.eye(D)))
                # 下一 token 预测：用当前 token 作为 query
                logits = S @ query
                hist_next_acc.append(int(np.argmax(logits) == tokens[t + 1]))
    # 用 S 做下一 token 预测的整体准确率
    correct = 0
    for t in range(1, T):
        q = X[t]
        correct += int(np.argmax(S @ q) == tokens[t + 1])
    return S, np.array(hist_state), correct / (T - 1)


S1, state1, acc1 = run_ttt(kernel_size=1)
S2, state2, acc2 = run_ttt(kernel_size=2)

print('=== K=V（无 Short Conv） ===')
print(f'||S - I||_F = {np.linalg.norm(S1 - np.eye(D)):.6f}')
print(f'下一 token 准确率 = {acc1:.3f}（只会复制当前 token）')
print('\n=== K + Short Conv ===')
print(f'||S - I||_F = {np.linalg.norm(S2 - np.eye(D)):.6f}')
print(f'下一 token 准确率 = {acc2:.3f}')

# 理论：K=V 时最优解 S=I；Short Conv 时 S 学习 conv(k)->v 的非平凡映射
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(state1, label='K=V（无 Short Conv）')
ax.plot(state2, label='K + Short Conv')
ax.set_xlabel('最后 epoch 内的位置')
ax.set_ylabel(r'$\|S-I\|_F$')
ax.set_title('状态偏离单位阵：Short Conv 保住了非平凡记忆')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.bar(['K=V', 'K+ShortConv'], [acc1, acc2], color=['tab:gray', 'tab:blue'])
ax.axhline(1.0 / K, color='tab:red', ls=':', label='随机猜测')
ax.set_ylim(0, 1.05)
ax.set_ylabel('下一 token 准确率')
ax.set_title('把“预测自己”改成 NTP 后的效果')
ax.legend()
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_07_05_short_conv_ttt.png', dpi=150)
print('\n图已保存：fig_07_05_short_conv_ttt.png')
