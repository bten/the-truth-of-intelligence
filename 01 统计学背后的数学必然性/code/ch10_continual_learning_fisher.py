"""验证持续学习的贝叶斯-正则视角：Fisher 信息加权的参数保护与稳定性-可塑性权衡。

论文：Continual Learning of Large Language Models: A Comprehensive Survey
(Shi et al., ACM Computing Surveys, Vol.58 Issue 5, Art.120, DOI 10.1145/3735633)

核心机制：
1. 持续学习的理想目标 L(h)=Σ_{i<t} L_{D_i}(h) + L_{D_t}(h)。
   历史分布的数据不可得 → 用参数空间的二次正则近似：
   L_reg = λ ||θ - θ_{t-1}||²_Σ，Σ 是 Fisher 信息矩阵（各参数重要性的度量）。
   这正是把"旧任务后验"当作新任务先验的拉普拉斯近似（EWC）。
2. 遗忘度量：BWT（后向迁移，负=遗忘）、FWT（前向迁移，正=迁移增益）。
3. 稳定性-可塑性权衡：λ 太大 → 稳定性高但学不动新任务（可塑性差）；
   λ 太小 → 学得快但灾难性遗忘。存在一个最优 λ。
4. 对角 Fisher（只保留每个参数重要性）vs 全 Fisher：对角近似牺牲参数间相关性。

本脚本自包含：构造两个连续的二次损失任务，验证 EWC 正则相对 SGD 的遗忘缓解，
并扫描 λ 展示 U 形的"新任务误差 vs 旧任务遗忘"权衡。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(3735633)
d = 20                                   # 参数维度
# 任务 A 与任务 B 的二次损失：L_t(θ)=0.5 (θ-θ*_t)^T H_t (θ-θ*_t)
theta_A = np.zeros(d); theta_A[0] = 2.0   # 两个任务的最优参数在不同方向
theta_B = np.zeros(d); theta_B[5] = 2.0

def make_quad(H_diag, center):
    H = np.diag(H_diag)
    def loss(theta):
        diff = theta - center
        return 0.5 * diff @ H @ diff
    def grad(theta):
        return H @ (theta - center)
    return loss, grad

hA_diag = rng.uniform(0.5, 2.0, d)        # 各参数在任务 A 上的曲率（≈Fisher 对角）
hB_diag = rng.uniform(0.5, 2.0, d)
lossA, gradA = make_quad(hA_diag, theta_A)
lossB, gradB = make_quad(hB_diag, theta_B)

def train(loss_old, grad_old, loss_new, grad_new, F, lam, steps=600, lr=0.02):
    """先在任务 A 上训练到收敛得 θ_A*，再用 EWC 正则在任务 B 上训练。"""
    theta = np.zeros(d).copy()
    for _ in range(steps):                 # 阶段 1：学任务 A
        theta -= lr * gradA(theta)
    theta_star_A = theta.copy()
    F = np.diag(F)                          # Fisher = 曲率（拉普拉斯近似）
    for _ in range(steps):                  # 阶段 2：学任务 B，加 EWC 正则
        g = grad_new(theta) + lam * F @ (theta - theta_star_A)
        theta -= lr * g
    return theta_star_A, theta

# ---------- 1. SGD vs EWC：遗忘对比 ----------
lam = 5.0
theta_star_A, theta_sgd = train(lossA, gradA, lossB, gradB, np.zeros(d), 0.0)
_, theta_ewc = train(lossA, gradA, lossB, gradB, hA_diag, lam)
print("== 学完任务 B 后，在任务 A 上的损失（越小=遗忘越少）==")
print(f"普通 SGD  : {lossA(theta_sgd):.4f}")
print(f"EWC(λ={lam}): {lossA(theta_ewc):.4f}")
print(f"任务 A 最优参数处损失: {lossA(theta_star_A):.6f}")
print(f"→ EWC 把旧任务遗忘降低了 {(1-lossA(theta_ewc)/lossA(theta_sgd))*100:.1f}%")

# ---------- 2. 扫描 λ：稳定性-可塑性 U 形权衡 ----------
lams = np.logspace(-2, 1.5, 40)   # 控制在数值稳定区间（λ≤~31，过大 lr·λ·F 会发散）
err_new = []
forget_old = []
for l in lams:
    _, th = train(lossA, gradA, lossB, gradB, hA_diag, l)
    err_new.append(lossB(th))
    forget_old.append(lossA(th))
err_new = np.array(err_new); forget_old = np.array(forget_old)
# BWT 定义（后向迁移）：旧任务性能下降量，负值越大遗忘越严重；此处用损失增量表示遗忘程度
print("\n== λ 扫描：可塑性 vs 稳定性 ==")
for l in [0.01, 0.1, 1.0, 10.0, 30.0]:
    i = np.argmin(np.abs(lams - l))
    print(f"λ={l:6.2f}: 新任务误差={err_new[i]:.4f}, 旧任务遗忘损失={forget_old[i]:.4f}")
print("→ λ 太小：新任务学得好但遗忘严重；λ 太大：不忘但学不动新任务")

# ---------- 3. 对角 Fisher vs 全 Fisher ----------
# 构造带相关性的任务 A（H 非对角），比较对角近似与全矩阵
H_full = np.diag(hA_diag)
H_full[0, 1] = H_full[1, 0] = 1.2           # 参数 0、1 强相关
def lossA_full(theta):
    diff = theta - theta_A
    return 0.5 * diff @ H_full @ diff
def gradA_full(theta):
    return H_full @ (theta - theta_A)

# 用全 Fisher 保护
theta = np.zeros(d).copy()
for _ in range(600):
    theta -= 0.02 * gradA_full(theta)
theta_star = theta.copy()
for _ in range(600):
    g = gradB(theta) + lam * H_full @ (theta - theta_star)
    theta -= 0.02 * g
loss_full = lossA_full(theta)

# 用对角 Fisher 保护（忽略相关性）
theta = np.zeros(d).copy()
for _ in range(600):
    theta -= 0.02 * gradA_full(theta)
theta_star = theta.copy()
for _ in range(600):
    g = gradB(theta) + lam * np.diag(np.diag(H_full)) @ (theta - theta_star)
    theta -= 0.02 * g
loss_diag = lossA_full(theta)
print("\n== 对角 Fisher vs 全 Fisher（旧任务损失）==")
print(f"全 Fisher : {loss_full:.4f}")
print(f"对角 Fisher: {loss_diag:.4f}")
print("→ 对角近似丢掉参数间相关性：效果依相关结构而定（本例差异很小，强相关任务会明显变差），")
print("   但存储从 O(d²) 降到 O(d)，LLM 上不得不用对角 Fisher（EWC 的标准做法）")

# ---------- 可视化 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.bar(['SGD', f'EWC λ={lam}'], [lossA(theta_sgd), lossA(theta_ewc)], color=['#d62728', '#2ca02c'])
ax.set_ylabel('任务 A 损失（遗忘程度）')
ax.set_title('(a) EWC 缓解灾难性遗忘')

ax = axes[1]
ax.plot(lams, err_new, label='新任务误差（可塑性）', color='#1f77b4')
ax.plot(lams, forget_old, label='旧任务遗忘（稳定性）', color='#d62728')
ax.set_xscale('log')
ax.set_xlabel('正则强度 λ')
ax.set_ylabel('损失')
ax.set_title('(b) 稳定性-可塑性权衡')
ax.legend(loc='upper left')

ax = axes[2]
ax.bar(['全 Fisher', '对角 Fisher'], [loss_full, loss_diag], color=['#2ca02c', '#ff7f0e'])
ax.set_ylabel('任务 A 损失')
ax.set_title('(c) 对角近似的代价')

plt.tight_layout()
out = 'fig_01_10_continual_learning_fisher.png'
plt.savefig(out, dpi=130)
print(f"\n图已保存: {out}")
