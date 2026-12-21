import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t, f

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(333)
K_groups = 8
n_per_group = 15
alpha_single = 0.05
sim_rounds = 10000

false_alarm_count = 0

for _ in range(sim_rounds):
    data_groups = np.random.normal(0, 1, (K_groups, n_per_group))
    group_means = np.mean(data_groups, axis=1)
    group_vars = np.var(data_groups, axis=1, ddof=1)

    found_false_positive = False
    for i in range(K_groups):
        for j in range(i + 1, K_groups):
            sp2 = ((n_per_group - 1)*group_vars[i] + (n_per_group - 1)*group_vars[j]) / (2 * n_per_group - 2)
            t_val = np.abs(group_means[i] - group_means[j]) / np.sqrt(sp2 * (2.0 / n_per_group))
            if t_val > t.ppf(1 - alpha_single/2, df=2*n_per_group-2):
                found_false_positive = True
                break
        if found_false_positive:
            break
    if found_false_positive:
        false_alarm_count += 1

print(f"=== 多重检验假阳性崩塌警示 ===")
print(f"对 {K_groups} 个毫无区别的组进行盲目多次两两 t 检验，整体误报犯错概率实测高达: {false_alarm_count / sim_rounds * 100:.2f}% (远超假定的 5% !)")

np.random.seed(777)
g1 = np.random.normal(10.0, 2.0, 20)
g2 = np.random.normal(10.2, 2.0, 20)
g3 = np.random.normal(14.5, 2.0, 20)
all_data = np.concatenate([g1, g2, g3])

N_total = len(all_data)
K_cat = 3
grand_mean = np.mean(all_data)

ssa = 20 * (np.mean(g1) - grand_mean)**2 + 20 * (np.mean(g2) - grand_mean)**2 + 20 * (np.mean(g3) - grand_mean)**2
df_ssa = K_cat - 1
msa = ssa / df_ssa

sse = np.sum((g1 - np.mean(g1))**2) + np.sum((g2 - np.mean(g2))**2) + np.sum((g3 - np.mean(g3))**2)
df_sse = N_total - K_cat
mse = sse / df_sse

F_stat = msa / mse
p_value = 1.0 - f.cdf(F_stat, df_ssa, df_sse)

print(f"\n=== ANOVA 手工几何分解表 ===")
print(f"组间处理平方和 SSA = {ssa:.3f} | 均方 MSA = {msa:.3f} | 自由度 = {df_ssa}")
print(f"组内随机残差和 SSE = {sse:.3f} | 均方 MSE = {mse:.3f} | 自由度 = {df_sse}")
print(f"全局终审 F 统计值 = {F_stat:.4f} | 极其精准显著 p值 = {p_value:.2e}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

axes[0].boxplot([g1, g2, g3], tick_labels=['组1', '组2', '组3'])
axes[0].set_title('方差分析数据分布')
axes[0].set_xlabel('组别')
axes[0].set_ylabel('数值')
axes[0].grid(True)

labels = ['组间方差', '组内方差']
values = [msa, mse]
axes[1].bar(labels, values, color=['skyblue', 'lightgreen'])
axes[1].set_ylabel('均方')
axes[1].set_title('方差分析的均方分解')
axes[1].grid(True, axis='y')

plt.tight_layout()
plt.savefig('fig_01_08_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_08_01.png")