import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(2026)

cluster_gpu_capacity = 100.0

n_requests = 800
gpu_demands = np.random.uniform(5.0, 15.0, n_requests)
bids_rewards = np.zeros(n_requests)
bids_rewards[:700] = gpu_demands[:700] * np.random.uniform(1.0, 2.5)
bids_rewards[700:] = gpu_demands[700:] * np.random.uniform(15.0, 30.0)

capacity_greedy = cluster_gpu_capacity
rev_greedy = 0.0
greedy_gpu_usage = []

for j in range(n_requests):
    if gpu_demands[j] <= capacity_greedy:
        rev_greedy += bids_rewards[j]
        capacity_greedy -= gpu_demands[j]
    greedy_gpu_usage.append(cluster_gpu_capacity - capacity_greedy)

capacity_dual = cluster_gpu_capacity
rev_dual = 0.0
dual_gpu_usage = []

L_price = 0.5
U_price = 35.0
beta_base = (U_price / L_price) ** (1.0 / cluster_gpu_capacity)
current_shadow_price = L_price

for j in range(n_requests):
    required_cost = gpu_demands[j] * current_shadow_price
    
    if gpu_demands[j] <= capacity_dual and bids_rewards[j] >= required_cost:
        rev_dual += bids_rewards[j]
        capacity_dual -= gpu_demands[j]
        current_shadow_price = current_shadow_price * (beta_base ** gpu_demands[j])
    dual_gpu_usage.append(cluster_gpu_capacity - capacity_dual)

print("=== 万卡 AI 集群流式调度收益实决 ===")
print(f"1. 盲目贪心先来先接调度最终累积总收益 = ${rev_greedy:,.2f}")
print(f"2. 在线原始-对偶影子门阀最终累积总收益 = ${rev_dual:,.2f}")
print(f"对偶指数影子阀门强行拦截低价耗卡单，给高价大单守出宝贵显存，利润猛增 {(rev_dual/rev_greedy - 1)*100:.1f}%!")

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

steps_x = np.arange(n_requests)
axes[0].plot(steps_x, greedy_gpu_usage, 'r-', lw=2.5, label='贪心 FCFS 显存消耗')
axes[0].plot(steps_x, dual_gpu_usage, 'b-', lw=3.0, label='在线对偶调控')
axes[0].axvline(700, color='m', ls='--', lw=2.0, label='第 700 单起，极高利润大单流开始突袭')
axes[0].set_title('集群 GPU 卡显存占用轨迹对比', fontsize=12)
axes[0].set_xlabel('流式在线请求到达序号', fontsize=11)
axes[0].set_ylabel('已分配占用的 GPU 卡数数量', fontsize=11)
axes[0].legend(loc='lower right'); axes[0].grid(True, alpha=0.3)

cap_range = np.linspace(0, cluster_gpu_capacity, 200)
price_curve = L_price * (beta_base ** cap_range)
axes[1].plot(cap_range, price_curve, 'g-', lw=3.2)
axes[1].set_title('核心几何引擎：单卡对偶影子价格随已用显存的指数攀升势能', fontsize=12)
axes[1].set_xlabel('已分配使用的集群 GPU 卡数', fontsize=11)
axes[1].set_ylabel('接纳额外一单位卡的最低对偶底价', fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_03_10_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_03_10_01.png")