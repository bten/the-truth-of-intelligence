"""验证 LATS（ICML 2024）的核心：UCT 上界驱动的蒙特卡洛树搜索。

依据 andyz245/LanguageAgentTreeSearch：把语言模型的推理/行动/规划统一为
在"离散语义状态空间"上的 MCTS。每个节点是部分思路或行动序列，
用 UCT（Upper Confidence Bound applied to Trees）选择要展开的节点：

    UCT(s,a) = Q(s,a) + c * sqrt(2 ln N(s) / N(s,a))

其中 Q 是累计奖励均值（利用），第二项是探索 Bonus（探索）。
这对应本书第 4 章"思维树在离散语义流形上的 UCT 上界"。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(10)

class Node:
    def __init__(self, name):
        self.name = name
        self.N = 0          # 访问次数
        self.Q = 0.0        # 累计奖励均值
        self.children = []

    def uct(self, parent_N, c=1.4):
        if self.N == 0:
            return float('inf')   # 未访问节点优先探索
        return self.Q + c * np.sqrt(2 * np.log(parent_N) / self.N)


def uct_bonus(parent_N, child_N, c=1.4):
    """探索项随父节点访问数增大而增、随自身访问数增大而减。"""
    if child_N == 0:
        return float('inf')
    return c * np.sqrt(2 * np.log(max(parent_N, 2)) / child_N)


# (1) UCT 探索项形状
parent_Ns = np.array([10, 100, 1000])
child_Ns = np.arange(1, 50)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']  # 4 个动作各一色（原书漏第4色，最优动作未被绘制）
for pn, col in zip(parent_Ns, colors):
    bonus = 1.4 * np.sqrt(2 * np.log(pn) / child_Ns)
    axes[0].plot(child_Ns, bonus, color=col, lw=2, label=f'N(parent)={pn}')
axes[0].set_title('UCT 探索项：自身访问越多 bonus 越小')
axes[0].set_xlabel('子节点访问数 N(s,a)'); axes[0].set_ylabel('探索 bonus')
axes[0].legend(); axes[0].grid(alpha=0.3)

# (2) 简化 MCTS：4 个候选动作，奖励均值分别 0.1/0.4/0.7/0.9（带噪声）
# 验证 UCT 最终把最多访问分配给最优动作，但仍保留对次优的探索
arm_rewards = [0.1, 0.4, 0.7, 0.9]
k = len(arm_rewards)
nodes = [Node(f'动作{i}') for i in range(k)]
total = 0
visit_history = []
for _ in range(2000):
    # 选择：最大化 UCT
    scores = [nd.uct(max(total, 1)) for nd in nodes]
    idx = int(np.argmax(scores))
    nd = nodes[idx]
    # 模拟：采样奖励（最优动作奖励高）
    r = np.random.randn() * 0.15 + arm_rewards[idx]
    nd.N += 1
    nd.Q += (r - nd.Q) / nd.N     # 增量均值
    total += 1
    visit_history.append([n.N for n in nodes])

visits = np.array([n.N for n in nodes])
Qs = np.array([n.Q for n in nodes])
print("各动作访问次数:", visits, "占比:", np.round(visits / visits.sum(), 3))
print("各动作奖励估计:", np.round(Qs, 3))
print(f"最优动作(动作3)被访问最多: {np.argmax(visits) == 3}")
print(f"次优动作仍被探索(访问>0): {np.all(visits > 0)}")

visit_history = np.array(visit_history)
for i, col in zip(range(k), colors):
    axes[1].plot(visit_history[:, i] / (np.arange(1, 2001)[:, None]).flatten() * 100,
                 color=col, lw=1.5, label=f'动作{i} (真值{arm_rewards[i]})')
axes[1].set_title('UCT 访问分配：趋向最优但保留探索')
axes[1].set_xlabel('MCTS 迭代次数'); axes[1].set_ylabel('访问占比 (%)')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_08_04_lats_uct.png', dpi=150)
plt.show()
