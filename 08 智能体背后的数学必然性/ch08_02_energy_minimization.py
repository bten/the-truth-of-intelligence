# -*- coding: utf-8 -*-
"""4.12 能量最小化统一推理与规划
论文：Unifying Reasoning and Planning through Energy Minimization (arXiv:2612.07853)

核心结论：EMS（Energy Minimization Search）用共享训练目标与**时间不变能量最小化**
统一推理与规划：结合 Equilibrium Matching 与可选对比监督学习能量函数，
能量值评估候选、能量梯度引导精化，推理时在固定地貌上分配额外计算。
四种推理任务上函数评估更少、参数比扩散式 EBM 基线少 33-40%。

本脚本数值验证：
  1. 构造一个可解的能量地貌（多个吸引子），用能量值评估候选；
  2. 比较"纯随机搜索"与"能量梯度引导精化"（EMS）的函数评估次数；
  3. 验证"推理"与"规划"在同一能量函数下都是下山过程——
     推理=在固定地貌上找低能解，规划=沿能量梯度生成轨迹。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')

cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7853)

# ---------- 能量地貌：多个高斯吸引子 ----------
centers = np.array([[1.0, 1.0], [-1.0, 0.8], [0.0, -1.2], [1.5, -0.5]])
weights = np.array([1.0, 0.8, 1.2, 0.6])

def energy(x):
    """能量 = -log-sum-exp 吸引子势 + 二次约束（越低越好）。"""
    x = np.atleast_2d(x)
    d2 = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    logsum = np.log(np.sum(weights[None, :] * np.exp(-d2 / (2 * 0.3 ** 2)), axis=1) + 1e-12)
    E = -logsum + 0.05 * np.sum(x ** 2, axis=1)
    return E if E.size > 1 else E[0]

def energy_grad(x):
    """数值梯度（避免解析复杂）。"""
    x = np.asarray(x, dtype=float).ravel().copy()
    g = np.zeros_like(x)
    eps = 1e-5
    for i in range(len(x)):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        g[i] = (energy(xp) - energy(xm)) / (2 * eps)
    return g

# ---------- 1. 纯随机搜索 vs 能量梯度精化 ----------
def random_search(budget):
    xs = rng.uniform(-2.5, 2.5, size=(budget, 2))
    es = energy(xs)
    best = np.min(es)
    trajectory = np.array([np.min(es[:i + 1]) for i in range(budget)])
    return best, trajectory, xs[np.argmin(es)]

def ems_search(budget, n_restarts=5, steps=30):
    """EMS：多起点 + 能量梯度下山，在固定地貌上分配计算。"""
    xs_init = rng.uniform(-2.5, 2.5, size=(n_restarts, 2))
    best = np.inf
    best_x = None
    traj = []
    # 模拟函数评估预算：每个起点 steps 步 × 每步约 3 次能量查询（值+梯度2）
    for x in xs_init:
        x = x.copy()
        for s in range(steps):
            if len(traj) * 3 >= budget:
                break
            e = energy(x)
            g = energy_grad(x)
            traj.append(e)
            if e < best:
                best, best_x = e, x.copy()
            x = x - 0.15 * g
    return best, np.array(traj), best_x

budget = 400
best_r, traj_r, x_r = random_search(budget)
best_e, traj_e, x_e = ems_search(budget)
print("随机搜索: 最低能量 %.4f (%d 次评估)" % (best_r, budget))
print("EMS 精化: 最低能量 %.4f (%d 次评估)" % (best_e, len(traj_e) * 3))
print("EMS 用 %.0f%% 的评估预算达到更低能量: %s" %
      (100 * len(traj_e) * 3 / budget, best_e < best_r))

# ---------- 2. 推理=下山，规划=沿梯度生成轨迹 ----------
# 推理：从随机点到最近吸引子（下山）
x_infer = np.array([-1.8, 1.6])
path_infer = [x_infer.copy()]
for _ in range(40):
    x_infer = x_infer - 0.1 * energy_grad(x_infer)
    path_infer.append(x_infer.copy())
path_infer = np.array(path_infer)

# 规划：从起点到目标吸引子，能量沿路下降
start = np.array([2.2, 2.0])
goal = centers[0]
x_plan = start.copy()
path_plan = [x_plan.copy()]
for _ in range(50):
    g = energy_grad(x_plan) + 0.5 * (x_plan - goal)
    x_plan = x_plan - 0.1 * g
    path_plan.append(x_plan.copy())
path_plan = np.array(path_plan)

E_infer = energy(path_infer)
E_plan = energy(path_plan)
print("推理路径能量: %.4f -> %.4f" % (E_infer[0], E_infer[-1]))
print("规划路径能量: %.4f -> %.4f" % (E_plan[0], E_plan[-1]))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

# 能量地貌等高线
xx, yy = np.meshgrid(np.linspace(-2.5, 2.5, 100), np.linspace(-2.5, 2.5, 100))
ZZ = energy(np.c_[xx.ravel(), yy.ravel()]).reshape(100, 100)
ax[0].contourf(xx, yy, ZZ, levels=20, cmap='viridis', alpha=0.85)
ax[0].scatter(centers[:, 0], centers[:, 1], c='red', s=40, marker='*', label='吸引子')
ax[0].plot(path_infer[:, 0], path_infer[:, 1], 'w-', lw=2, label='推理=下山')
ax[0].plot(path_plan[:, 0], path_plan[:, 1], 'c--', lw=2, label='规划=轨迹')
ax[0].set_xlabel('$x_1$'); ax[0].set_ylabel('$x_2$')
ax[0].set_title('(a) 共享能量地貌')
ax[0].legend(fontsize=8)

ax[1].plot(traj_r, c='crimson', lw=2, label='随机搜索')
ax[1].plot(traj_e, c='steelblue', lw=2, label='EMS 梯度精化')
ax[1].set_xlabel('函数评估次数')
ax[1].set_ylabel('当前最优能量')
ax[1].set_title('(b) 能量引导减少评估')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

ax[2].plot(E_infer, 'w-', lw=2)
ax[2].plot(E_plan, 'c--', lw=2)
ax[2].set_xlabel('步数')
ax[2].set_ylabel('能量')
ax[2].set_title('(c) 推理与规划都是下山')
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_02_energy_minimization.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
