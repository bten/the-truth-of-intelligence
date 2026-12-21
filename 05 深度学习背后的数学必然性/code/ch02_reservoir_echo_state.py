"""验证 reservoirpy 的回声状态网络核心：谱半径 rho(W)<1 ⇒ 收缩映射 ⇒ 回声状态性质。

储备池状态 h_{t+1} = tanh(W_in u_t + W h_t)，输入权重 W_in 与循环权重 W 随机固定，
只训练线性读出 W_out。回声状态性质（ESP）成立的充分条件是谱半径 rho(W)<1：
W 作为收缩映射使初始状态的影响指数衰减，于是 h_t 成为输入历史的唯一函数。

本脚本纯 NumPy 验证：
1. rho(W)<1 时两条不同初值轨迹渐近同步（ESP 成立），rho(W)>1 时不同步；
2. 衰减率由谱半径定量决定；
3. 在 Mackey-Glass 混沌序列上，ESN 用岭回归读出即达极低 NMSE（"只训练读出"的充分性）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(41)


def make_reservoir(N, rho, seed, input_scale=1.0):
    rg = np.random.default_rng(seed)
    W = rg.normal(0, 1, (N, N)) / np.sqrt(N)
    eig = np.linalg.eigvals(W)
    W = W * rho / np.max(np.abs(eig))
    Win = rg.uniform(-input_scale, input_scale, (N, 1))
    return W, Win


def step(h, u, W, Win):
    return np.tanh(Win @ u + W @ h)


# ---- 1 & 2. ESP：不同初值同步，衰减率由 rho 决定 ----
N = 100
T = 400
rhos = [0.3, 0.7, 0.95, 1.3]
curves = {}
print("=== 1. 回声状态性质：不同初值的同步 ===")
for rho in rhos:
    W, Win = make_reservoir(N, rho, 42)
    ha = rng.normal(0, 0.5, N)
    hb = rng.normal(0, 0.5, N) + rng.normal(0, 0.5, N)  # 不同初值
    d = []
    for t in range(T):
        ha = step(ha, np.array([0.0]), W, Win)  # 无输入，纯看 W 的收缩性
        hb = step(hb, np.array([0.0]), W, Win)
        d.append(np.linalg.norm(ha - hb))
    curves[rho] = np.array(d)
    print(f"rho={rho:4.2f}: ||h_a-h_b|| 起始 {d[0]:.4f} → 末 {d[-1]:.2e} "
          f"(衰减 {d[0]/max(d[-1],1e-16):.1e}×)")

# ---- 3. Mackey-Glass 预测：只训练线性读出 ----
# 生成离散 Mackey-Glass 混沌序列
def mackey_glass(n, beta=0.2, gamma=0.1, tau=17, n_exp=10, dt=1.0):
    x = np.zeros(n + tau)
    x[0] = 1.2
    for t in range(1, n + tau):
        xtau = x[t - tau] if t >= tau else x[0]
        x[t] = x[t - 1] + dt * (beta * xtau / (1 + xtau ** n_exp) - gamma * x[t - 1])
    return x[tau:]


mg = mackey_glass(3000)
print(f"\n=== 3. Mackey-Glass 预测（只训练读出）===")
print(f"序列范围 [{mg.min():.3f}, {mg.max():.3f}], 标准差 {mg.std():.3f}")

N = 300
W, Win = make_reservoir(N, 0.9, 7, input_scale=0.5)
# 收集状态
H = np.zeros((len(mg), N))
h = np.zeros(N)
for t in range(len(mg)):
    h = step(h, np.array([mg[t]]), W, Win)
    H[t] = h

# 用前 2000 步训练读出，预测下一步
n_train = 2000
X_train = H[:n_train - 1]
y_train = mg[1:n_train]
X_test = H[n_train:-1]
y_test = mg[n_train + 1:]

# 岭回归：W_out = (X^T X + lambda I)^-1 X^T y
lam = 1e-3
G = X_train.T @ X_train + lam * np.eye(N)
Wout = np.linalg.solve(G, X_train.T @ y_train)
y_pred = X_test @ Wout
nmse = np.mean((y_pred - y_test) ** 2) / np.var(y_test)
print(f"岭回归读出 NMSE = {nmse:.6f} (归一化均方误差，越小越好)")
print(f"预测相关系数 = {np.corrcoef(y_pred, y_test)[0,1]:.5f}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
for rho in [0.3, 0.7, 0.95]:
    ax.plot(curves[rho], label=f'rho={rho}')
ax.set_yscale('log'); ax.set_xlabel('时间步'); ax.set_ylabel('||h_a - h_b||')
ax.set_title('(a) rho<1：初值影响指数衰减'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(curves[1.3], color='tab:red', label='rho=1.3 (>1)')
ax.plot(curves[0.7], color='tab:blue', label='rho=0.7 (<1)')
ax.set_yscale('log'); ax.set_xlabel('时间步'); ax.set_ylabel('||h_a - h_b||')
ax.set_title('(b) rho>1：不收缩，ESP 失效'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(y_test[:300], 'k-', lw=1, alpha=0.7, label='真值')
ax.plot(y_pred[:300], 'tab:red', lw=1, alpha=0.8, label='ESN 预测')
ax.set_xlabel('时间'); ax.set_title(f'(c) Mackey-Glass 预测 NMSE={nmse:.4f}'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_05_02_reservoir_echo_state.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
