import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

def kl_divergence(q, p):
    mask = (p > 0) & (q > 0)
    return np.sum(q[mask] * np.log(q[mask] / p[mask]))

def free_energy(q, p_o_given_s, p_s):
    p_os = p_o_given_s * p_s
    p_os /= np.sum(p_os)
    return kl_divergence(q, p_os)

np.random.seed(42)
s_dim = 5
o_dim = 3

true_state = 2
p_s = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
p_o_given_s = np.array([
    [0.8, 0.15, 0.05],
    [0.2, 0.6, 0.2],
    [0.05, 0.3, 0.65],
    [0.15, 0.5, 0.35],
    [0.3, 0.4, 0.3]
])

observation = 2
p_o = np.sum(p_o_given_s[:, observation] * p_s)
log_evidence = np.log(p_o)
surprise = -log_evidence

print(f"真实观测证据 p(o) = {p_o:.4f}")
print(f"惊讶度 Surprise = -ln p(o) = {surprise:.4f}")
print()

n_samples = 50
q_samples = []
f_values = []
kl_values = []

for _ in range(n_samples):
    q = np.random.dirichlet(np.ones(s_dim))
    q_samples.append(q)
    kl = kl_divergence(q, p_o_given_s[:, observation] * p_s)
    kl_values.append(kl)
    f = kl - log_evidence
    f_values.append(f)

f_values = np.array(f_values)
kl_values = np.array(kl_values)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.scatter(kl_values, f_values, c='blue', alpha=0.6, label='随机变分分布 q(s)')
ax1.axhline(y=surprise, color='red', linestyle='--', linewidth=2, label=f'惊讶度下界 = {surprise:.4f}')
ax1.plot(kl_values, kl_values - log_evidence, 'k-', linewidth=1, alpha=0.3)
ax1.set_xlabel('KL散度 D_KL(q || p(s|o))')
ax1.set_ylabel('变分自由能 F')
ax1.set_title('变分自由能 vs KL散度：自由能恒大于惊讶度下界')
ax1.legend()
ax1.grid(True, alpha=0.3)

optimal_q_idx = np.argmin(f_values)
optimal_q = q_samples[optimal_q_idx]
bar_colors = ['lightgray'] * s_dim
bar_colors[true_state] = 'darkblue'

ax2.bar(range(s_dim), optimal_q, color=bar_colors)
ax2.bar(range(s_dim), p_o_given_s[:, observation] * p_s / np.sum(p_o_given_s[:, observation] * p_s), 
        color='red', alpha=0.3, label='真实后验 p(s|o)')
ax2.set_xlabel('隐状态 s')
ax2.set_ylabel('概率')
ax2.set_title(f'最优变分分布 q*(s) vs 真实后验 p(s|o)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_08_01_01.png', dpi=150)
plt.show()

print(f"=== 变分自由能原理验证 ===")
print(f"最优变分分布 q*(s) 状态概率:")
for i, prob in enumerate(optimal_q):
    print(f"  s={i}: {prob*100:.2f}%")
print(f"自由能最小值: {np.min(f_values):.4f}")
print(f"惊讶度下界: {surprise:.4f}")
print(f"验证 F >= -ln p(o): {np.min(f_values) >= surprise - 1e-6} (恒成立!)")
print()
print(f"图表已保存至 fig_08_01_01.png")