import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import time

def get_chinese_font():
    font_path = 'C:/Windows/Fonts/simhei.ttf'
    if fm.fontManager.findfont('SimHei') is not None:
        return 'SimHei'
    try:
        fm.fontManager.addfont(font_path)
        return 'SimHei'
    except:
        return 'DejaVu Sans'

plt.rcParams['font.sans-serif'] = [get_chinese_font()]
plt.rcParams['axes.unicode_minus'] = False

def standard_attention(Q, K, V):
    n, d = Q.shape
    scores = Q @ K.T / np.sqrt(d)
    scores -= scores.max(axis=-1, keepdims=True)
    A = np.exp(scores)
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V

def linear_attention(Q, K, V):
    n, d = Q.shape
    KV = K.T @ V
    Z = 1 / (Q @ K.sum(axis=0) + 1e-6)
    return (Q @ KV) * Z[:, None]

def delta_rule_update(S_prev, k_t, v_t, beta_t, alpha_t):
    d_k, d_v = S_prev.shape
    I = np.eye(d_k)
    S_t = (I - beta_t * np.outer(k_t, k_t)) @ np.diag(alpha_t) @ S_prev + beta_t * np.outer(k_t, v_t)
    return S_t

def kda_recurrent(Q, K, V, alpha, beta):
    n, d_k = Q.shape
    d_v = V.shape[1]
    S = np.zeros((d_k, d_v))
    outputs = []
    
    for t in range(n):
        S = delta_rule_update(S, K[t], V[t], beta[t], alpha[t])
        o_t = S.T @ Q[t]
        outputs.append(o_t)
    
    return np.array(outputs)

def compute_fine_grained_gate(x, W_alpha_down, W_alpha_up):
    return 1 / (1 + np.exp(-(W_alpha_up @ W_alpha_down @ x)))

def compute_learning_rate(x, W_beta):
    return 1 / (1 + np.exp(-(W_beta @ x)))

def attention_residuals(Q, K, V, layer_idx, residual_prob=0.02):
    n, d = Q.shape
    
    if layer_idx == 0:
        return standard_attention(Q, K, V), Q
    
    scores = Q @ K.T / np.sqrt(d)
    scores -= scores.max(axis=-1, keepdims=True)
    A = np.exp(scores)
    A /= A.sum(axis=-1, keepdims=True)
    
    attn_out = A @ V
    
    n_residual = int(n * residual_prob)
    residual_idx = np.random.choice(n, n_residual, replace=False)
    attn_out[residual_idx] = Q[residual_idx]
    
    return attn_out, Q

np.random.seed(42)
d = 64
sequence_lengths = [64, 128, 256, 512, 1024]

standard_times = []
linear_times = []
kda_times = []

for n in sequence_lengths:
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    alpha = np.random.uniform(0.9, 1.0, (n, d))
    beta = np.random.uniform(0.01, 0.1, n)
    
    t0 = time.time()
    for _ in range(10):
        standard_attention(Q, K, V)
    standard_times.append((time.time() - t0) / 10)
    
    t0 = time.time()
    for _ in range(10):
        linear_attention(Q, K, V)
    linear_times.append((time.time() - t0) / 10)
    
    t0 = time.time()
    for _ in range(10):
        kda_recurrent(Q, K, V, alpha, beta)
    kda_times.append((time.time() - t0) / 10)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(sequence_lengths, standard_times, 'b-o', label=r'标准注意力 O($n^2$)')
ax1.plot(sequence_lengths, linear_times, 'r-s', label=r'线性注意力 O($n$)')
ax1.plot(sequence_lengths, kda_times, 'g-^', label=r'KDA Delta规则')
ax1.set_xlabel(r'序列长度 $n$')
ax1.set_ylabel('推理时间（秒）')
ax1.set_title(r'Kimi Delta Attention 效率对比：O($n^2$) $\to$ O($n$)')
ax1.legend()
ax1.grid(True, alpha=0.3)

speedup = np.array(standard_times) / np.array(kda_times)
ax2.bar([str(n) for n in sequence_lengths], speedup, color='darkblue')
ax2.set_xlabel('序列长度 n')
ax2.set_ylabel('加速比（标准注意力 / KDA）')
ax2.set_title('KDA在不同序列长度下的加速效果')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_07_19_01.png', dpi=150)
plt.show()

print(f"=== Kimi K3 架构创新验证 ===")
print(f"Kimi Delta Attention（KDA）核心思想：")
print(f"  - Delta规则：S_t = (I - beta_t * k_t @ k_t.T) @ Diag(alpha_t) @ S_prev + beta_t * k_t @ v_t.T")
print(f"  - 细粒度对角门控 alpha_t 实现逐通道衰减控制")
print(f"  - 在百万token上下文中，解码速度提升约6.3倍")
print()
print(f"Attention Residuals（AttnRes）核心思想：")
print(f"  - 选择性检索跨深度表征，而非无差别累积")
print(f"  - 不到2%额外计算成本，换来了约25%训练效率提升")
print()
print(f"实验验证结果：")
for n, s in zip(sequence_lengths, speedup):
    print(f"  n={n}: KDA比标准注意力快 {s:.2f} 倍")
print()
print(f"图表已保存至 fig_07_19_01.png")