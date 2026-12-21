import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

def simulate_mm1(lamda, mu, max_time):
    current_time = 0.0
    arrival_times = []
    departure_times = []
    server_busy_until = 0.0
    
    while current_time < max_time:
        inter_arrival = np.random.exponential(1/lamda)
        current_time += inter_arrival
        arrival_times.append(current_time)
        
        service_time = np.random.exponential(1/mu)
        start_time = max(current_time, server_busy_until)
        end_time = start_time + service_time
        server_busy_until = end_time
        departure_times.append(end_time)
    
    return arrival_times, departure_times

lamda = 4.0
mu = 5.0
rho = lamda / mu
max_time = 10000.0

arrival_times, departure_times = simulate_mm1(lamda, mu, max_time)

W = np.mean(np.array(departure_times) - np.array(arrival_times))
L_sim = np.mean([sum((arr <= t) & (dep > t) for arr, dep in zip(arrival_times, departure_times)) 
                 for t in np.linspace(0, max_time, 1000)])

L_little = lamda * W

print("=== M/M/1 排队系统模拟 ===")
print(f"到达率 λ = {lamda}, 服务率 μ = {mu}")
print(f"系统利用率 ρ = {rho:.4f}")
print(f"平均逗留时间 W = {W:.4f}")
print(f"模拟平均队长 L_sim = {L_sim:.4f}")
print(f"利特尔法则 L = λW = {L_little:.4f}")
print(f"验证：L_sim ≈ L_little ? {np.isclose(L_sim, L_little, rtol=0.05)}")

rho_values = np.linspace(0.1, 0.95, 20)
L_values = []
W_values = []

for rho in rho_values:
    lamda = rho * mu
    arrival_times, departure_times = simulate_mm1(lamda, mu, 5000.0)
    W = np.mean(np.array(departure_times) - np.array(arrival_times))
    L_values.append(lamda * W)
    W_values.append(W)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.plot(rho_values, L_values, 'b-o', lw=2)
ax1.set_title('M/M/1 排队系统：平均队长随利用率变化', fontsize=14)
ax1.set_xlabel('系统利用率 ρ = λ/μ', fontsize=12)
ax1.set_ylabel('平均队长 L', fontsize=12)
ax1.grid(True, alpha=0.3)

ax2.plot(rho_values, W_values, 'r-o', lw=2)
ax2.set_title('M/M/1 排队系统：平均逗留时间随利用率变化', fontsize=14)
ax2.set_xlabel('系统利用率 ρ = λ/μ', fontsize=12)
ax2.set_ylabel('平均逗留时间 W', fontsize=12)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_03_09_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_03_09_01.png")