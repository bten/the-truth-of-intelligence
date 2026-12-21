import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(999)
def sample_reward(act):
    base = 120.0 if act == 0 else 90.0
    return base + np.random.normal(0, 15.0)

logits_no_base = np.array([0.0, 0.0])
grad_var_no_base = []

logits_with_base = np.array([0.0, 0.0])
state_baseline_v = 100.0
grad_var_with_base = []

lr = 0.04
batch_n = 40
steps = 150

for _ in range(steps):
    probs1 = np.exp(logits_no_base) / np.sum(np.exp(logits_no_base))
    acts1 = np.random.choice([0, 1], size=batch_n, p=probs1)
    rews1 = np.array([sample_reward(a) for a in acts1])
    
    grads_batch1 = []
    for a, r in zip(acts1, rews1):
        one_hot = np.zeros(2); one_hot[a] = 1.0
        d_log_pi = one_hot - probs1
        grads_batch1.append(d_log_pi[0] * r)
    grad_var_no_base.append(np.var(grads_batch1))
    logits_no_base += lr * np.mean(grads_batch1, axis=0)
    
    probs2 = np.exp(logits_with_base) / np.sum(np.exp(logits_with_base))
    acts2 = np.random.choice([0, 1], size=batch_n, p=probs2)
    rews2 = np.array([sample_reward(a) for a in acts2])
    
    state_baseline_v += 0.1 * (np.mean(rews2) - state_baseline_v)
    
    grads_batch2 = []
    for a, r in zip(acts2, rews2):
        one_hot = np.zeros(2); one_hot[a] = 1.0
        d_log_pi = one_hot - probs2
        advantage = r - state_baseline_v
        grads_batch2.append(d_log_pi[0] * advantage)
    grad_var_with_base.append(np.var(grads_batch2))
    logits_with_base += lr * np.mean(grads_batch2, axis=0)

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(range(1, steps+1), grad_var_no_base, 'r-', lw=1.8, alpha=0.8, label='无基线 REINFORCE 采样导数方差 (剧烈颠簸至上千单位, 撕裂参数方向)')
ax.plot(range(1, steps+1), grad_var_with_base, 'b-', lw=2.8, label='状态基线减除优势更新 Advantage (剔除底盘噪音, 方差极速收紧近零!)')

ax.set_title('策略梯度基线定理实证：减除与动作无关状态均值大幅收窄梯度采样方差', fontsize=13)
ax.set_xlabel('在线采样更新轮数 Steps', fontsize=11)
ax.set_ylabel('计算梯度的批量采样方差 Var(∇_θ J)', fontsize=11)
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_06_06_01.png', dpi=150)
plt.show()

print(f"无基线梯度方差均值: {np.mean(grad_var_no_base):.4f}")
print(f"带基线梯度方差均值: {np.mean(grad_var_with_base):.4f}")
print(f"方差降低了 {np.mean(grad_var_no_base)/np.mean(grad_var_with_base):.1f} 倍")