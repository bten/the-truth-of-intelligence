import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def target_unnormalized_density(x):
    peak1 = 0.4 * np.exp(-0.5 * ((x - (-2.0)) / 0.6)**2)
    peak2 = 0.6 * np.exp(-0.5 * ((x - 2.5) / 0.8)**2)
    return peak1 + peak2

def run_metropolis_hastings(n_steps, proposal_std, init_x=0.0):
    samples = np.zeros(n_steps)
    current_x = init_x
    accept_count = 0
    
    for i in range(n_steps):
        proposed_x = np.random.normal(current_x, proposal_std)
        
        prob_old = target_unnormalized_density(current_x)
        prob_new = target_unnormalized_density(proposed_x)
        
        acceptance_ratio = min(1.0, prob_new / prob_old)
        
        if np.random.uniform(0, 1) < acceptance_ratio:
            current_x = proposed_x
            accept_count += 1
            
        samples[i] = current_x
        
    print(f"MCMC 游走完毕！实测跨步接受率 = {accept_count / n_steps * 100:.2f}%")
    return samples

np.random.seed(666)
total_steps = 60000
burn_in = 5000

mcmc_chain = run_metropolis_hastings(total_steps, proposal_std=1.2, init_x=-4.0)
valid_samples = mcmc_chain[burn_in:]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

axes[0].plot(mcmc_chain[:800], color='teal', lw=1.2)
axes[0].axhline(-2.0, color='r', ls='--', label='左侧高峰顶 -2.0')
axes[0].axhline(2.5, color='orange', ls='--', label='右侧高峰顶 +2.5')
axes[0].set_title('Metropolis-Hastings 漫步轨迹 (在双峰间自适应穿梭)', fontsize=12)
axes[0].set_xlabel('游走迭代步数 Step', fontsize=11)
axes[0].set_ylabel('采样坐标位置 $X$', fontsize=11)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

x_grid = np.linspace(-5, 6, 400)
true_y = target_unnormalized_density(x_grid)
norm_const = np.trapezoid(true_y, x_grid)
true_pdf = true_y / norm_const

axes[1].hist(valid_samples, bins=100, density=True, color='mediumpurple', alpha=0.7, label='MCMC 采样频率直方图')
axes[1].plot(x_grid, true_pdf, 'r-', lw=2.8, label='真正复杂目标双峰理论密度')
axes[1].set_title('无需求解分母积分！单纯靠对齐跳跃完美还原复杂多峰真实后验', fontsize=12)
axes[1].set_xlabel('状态变量空间 $X$', fontsize=11)
axes[1].set_ylabel('概率密度 Density', fontsize=11)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_10_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_10_01.png")
