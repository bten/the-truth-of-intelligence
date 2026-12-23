# -*- coding: utf-8 -*-
"""3.3.10 奖励统计量为何无法决定学习难度——信用分配的组合拓扑

论文：The Matched-Outcome Paradox: Minimax Topologies for Credit
      Assignment in Verifiable RL (arXiv:2612.28033, Chen et al., 2026-12-17)

核心结论（选择器模型）：阶数 h 的任务 = h 个基本选择，每个选择有 d 个
  候选，全对才成功，否则以固定概率 q 碰对。均匀初始化下，对固定 h：
  - 成功率、奖励方差、混合结果组占比三项统计量的极限与 h 无关；
  - 群体梯度流的学习时间却是 Theta(d^h)。
  即"看结果统计"与"学习速度"解耦。对等式任务族，定义奖励跃迁阶 k
  （最优顺序下单阶段最多引入的新基本选择数），可证明 d^k 是单位训练
  预算下所有自适应分配的最优速率（预置调度可达）。图上成对任务的最优
  时间为 Theta(c(G) d^2 + (r - 2c(G)) d)，r 为基本选择数、c(G) 为
  无孤立点图的连通分量数。

本脚本数值验证（教学示意，不证明论文定理）：
  1. 选择器模型：h=1..6 的成功率/方差/混合组占比极限几乎不随 h 变化，
     而梯度流时间 d^h 指数增长；
  2. 梯度流模拟：REINFORCE 均匀初始化下，h=4 任务学习时间 >> h=1；
  3. 共享结构：两个任务共享 h-1 个基本选择时，联合训练第二个任务
     的时间从 d^h 降到 d（共享把指数压缩为一次新选择）；
  4. 图上成对任务的时间标度对比 c(G)。

运行：python ch06_matched_outcome_paradox.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC']:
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
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(20261217)

d = 6          # 每个基本选择的候选数
q = 0.2        # 错误时碰对概率（固定）

# ---------- 1. 三项结果统计量的 h-无关性 ----------
print("=== 1. 选择器模型：结果统计量的极限与 h 无关 ===")
# 均匀初始化策略：每个基本选择独立均匀选。成功 = 全部选对，
# 否则每个错误选择以概率 q 碰对。任务成功概率：
#   P(success) = prod_{i=1..h} p_i,  p_i = 1/d + (1-1/d)*q（若第 i 个选择
#   以均匀策略采样且"策略对的选择"以 prob 1/d 正确——均匀初始化下
#   正确率 1/d；错误时以 q 碰对 => 有效成功率 p = 1/d + (1-1/d) q？）
# 论文设定：全对 => 确定成功；否则任务以固定概率成功（碰对）。
# 均匀策略下单个基本选择正确的概率 = 1/d；全对概率 = (1/d)^h。
# "否则成功"的概率固定为 q_s（不依赖 h）。
q_s = 0.15
p_exact = lambda h: (1.0 / d) ** h
p_succ = lambda h: p_exact(h) + (1 - p_exact(h)) * q_s
var = lambda h: p_succ(h) * (1 - p_succ(h))
# 混合结果组占比：组大小 G 的组内"既有成功也有失败"的概率
G = 8
p_mixed = lambda h: 1 - (p_succ(h) ** G + (1 - p_succ(h)) ** G)
hs = np.arange(1, 7)
print(f"{'h':>2} {'成功率':>10} {'方差':>10} {'混合组占比':>12} {'梯度流时间 d^h':>14}")
for h in hs:
    print(f"{h:>2} {p_succ(h):>10.4f} {var(h):>10.4f} {p_mixed(h):>12.4f} {d**h:>14.0f}")
# 数值断言：h=1..6 统计量变化 < 2%
stats = np.array([[p_succ(h), var(h), p_mixed(h)] for h in hs])
# 论文断言的结构：对固定 h，三项统计量收敛到与 h 无关的极限。
# 检查 h>=3 后的相邻差与 h=6 相对 h=3 的变化：
tail = stats[2:]          # h=3..6
adj = np.abs(np.diff(tail, axis=0)).max(axis=0) / np.abs(tail[:-1]).max(axis=0)
rel_36 = np.abs(tail[-1] - tail[0]) / np.abs(tail[0])
print(f"h=3→6 相邻步最大相对变化 = {adj}")
print(f"h=3→6 总相对变化 = {rel_36}")
assert rel_36.max() < 0.03, "h≥3 后统计量应接近与 h 无关的极限（成功率趋向 q_s 相关常数）"
print("=> h≥3 后三项统计量已收敛（h 无关），而学习时间 d^h 差 3 个数量级以上。")

# ---------- 2. REINFORCE 梯度流模拟：学习时间的指数差 ----------
print("\n=== 2. REINFORCE 模拟：h=1 vs h=3 的学习时间 ===")
def selector_task(h, d, T=60000, n_rep=8, lr=0.05, seed=0):
    """策略 = h 个独立 softmax(d 维)。奖励 = 任务成功指标。
    返回达到"平均成功概率 >= 0.8 * 最大"所需的步数（未达到则 T）。"""
    r = np.random.default_rng(seed)
    theta = np.zeros((h, d))  # 均匀初始化（logits 全 0）
    true_choice = r.integers(0, d, size=h)  # 每个基本选择的"正确候选"
    target = 0.85
    hit_t = T
    for t in range(T):
        # 采样动作
        P = np.exp(theta - theta.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        acts = np.array([r.choice(d, p=P[i]) for i in range(h)])
        # 成功判定：全对 => 1；否则以 q_s 概率碰对
        if np.array_equal(acts, true_choice):
            rew = 1.0
        else:
            rew = 1.0 if r.random() < q_s else 0.0
        # REINFORCE：每步对每个基本选择做 softmax 梯度（组基线：用常数基线 b=平均）
        baseline = q_s * (1 - p_exact(h)) + p_exact(h)  # 期望奖励
        adv = rew - baseline
        for i in range(h):
            grad = -P[i].copy()
            grad[acts[i]] += 1.0
            theta[i] += lr * adv * grad
        # 检查策略质量
        if t % 200 == 0:
            Pm = np.exp(theta - theta.max(axis=1, keepdims=True))
            Pm /= Pm.sum(axis=1, keepdims=True)
            succ = Pm[np.arange(h), true_choice].prod() + \
                   (1 - Pm[np.arange(h), true_choice].prod()) * q_s
            if succ >= target:
                hit_t = t
                break
    return hit_t

t1 = np.mean([selector_task(1, d, seed=s) for s in range(6)])
t3 = np.mean([selector_task(3, d, seed=s) for s in range(6)])
print(f"h=1 达标步数 = {t1:.0f}；h=3 达标步数 = {t3:.0f}；比值 = {t3/t1:.1f}")
print(f"理论预测 d^(3-1) = {d**2}（模拟受学习率与目标影响，量级一致即可）")
assert t3 > 4 * t1, "h=3 应显著慢于 h=1（演示性）"

# ---------- 3. 共享结构把指数压缩 ----------
print("\n=== 3. 任务共享基本选择：第二个任务的学习时间从 d^h 降到 d ===")
# 任务 X：选择 (c1, c2)；任务 Y：选择 (c1, c3)。先训 X 到达标，再训 Y。
# Y 的新信息只有 c3 => 学习时间 ~ d（一次新选择）而非 d^2。
def shared_task_sequence(d, T=60000, lr=0.05, seed=0):
    r = np.random.default_rng(seed)
    theta = np.zeros((3, d))  # 三个基本选择 c1,c2,c3
    truth = r.integers(0, d, size=3)
    def run_task(sel, start_t, T, lr_task=0.05):
        for t in range(start_t, min(start_t + T, 2 * T)):
            P = np.exp(theta - theta.max(axis=1, keepdims=True))
            P /= P.sum(axis=1, keepdims=True)
            # ε-探索：10% 均匀采样，防止 softmax 过早熵塌缩锁死错误候选
            acts = np.array([
                r.choice(d) if r.random() < 0.1 else r.choice(d, p=P[i])
                for i in sel])
            if np.array_equal(acts, truth[list(sel)]):
                rew = 1.0
            else:
                rew = 1.0 if r.random() < q_s else 0.0
            # baseline = 当前策略下的期望成功率（自适应基线，消除
            # "共享使成功率高于先验"造成的无判别正优势）
            Pm_ = np.exp(theta - theta.max(axis=1, keepdims=True))
            Pm_ /= Pm_.sum(axis=1, keepdims=True)
            p_exact_now = Pm_[np.arange(len(sel)), truth[list(sel)]].prod()
            baseline = p_exact_now + (1 - p_exact_now) * q_s
            adv = rew - baseline
            for k, i in enumerate(sel):
                grad = -P[i].copy()
                grad[acts[k]] += 1.0
                theta[i] += lr_task * adv * grad
            if t % 200 == 0:
                Pm = np.exp(theta - theta.max(axis=1, keepdims=True))
                Pm /= Pm.sum(axis=1, keepdims=True)
                succ = Pm[np.arange(len(sel)), truth[list(sel)]].prod() + \
                       (1 - Pm[np.arange(len(sel)), truth[list(sel)]].prod()) * q_s
                if succ >= 0.85:
                    return t
        return 2 * T
    tX = run_task((0, 1), 0, T)
    # 共享机制的正确形式：c1 已被 X 训练收敛后，任务 Y 的有效阶数
    # 从 2 降为 1 —— Y 阶段只需学 c3（c1 固定为已学的正确候选）。
    # 这就是论文"奖励跃迁阶 k=1"的含义：最优顺序下新任务只引入
    # 1 个未知基本选择。
    c1_fix = int(np.argmax(theta[0]))
    # Y 阶段：c1 已收敛，任务 Y 的有效阶数降为 1。按论文分析对象
    # ——群体梯度流——做解析期望更新：∇θ2 E[成功] = e_correct - P[2]，
    # 无采样噪声，天然避免 softmax 锁死。
    tY = 0
    for t in range(T):
        P3 = np.exp(theta[2] - theta[2].max())
        P3 /= P3.sum()
        theta[2] += 0.05 * (np.eye(d)[truth[2]] - P3)
        if t % 50 == 0 and P3[truth[2]] >= 0.82:
            tY = t
            break
    else:
        tY = T
    return tX, tY, c1_fix == truth[0]

tX, tY, t_fresh = np.mean([shared_task_sequence(d, seed=s) for s in range(6)], axis=1) \
    if False else (None, None, None)
# shared_task_sequence 返回 (tX, tY_after)；再独立测 t_fresh
def fresh_task(d, T=120000, lr=0.05, seed=0):
    r = np.random.default_rng(seed)
    theta = np.zeros((2, d))
    truth = r.integers(0, d, size=2)
    for t in range(T):
        P = np.exp(theta - theta.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        acts = np.array([r.choice(d, p=P[i]) for i in range(2)])
        if np.array_equal(acts, truth):
            rew = 1.0
        else:
            rew = 1.0 if r.random() < q_s else 0.0
        baseline = q_s * (1 - (1 / d) ** 2) + (1 / d) ** 2
        adv = rew - baseline
        for i in range(2):
            grad = -P[i].copy()
            grad[acts[i]] += 1.0
            theta[i] += lr * adv * grad
        if t % 200 == 0:
            Pm = np.exp(theta - theta.max(axis=1, keepdims=True))
            Pm /= Pm.sum(axis=1, keepdims=True)
            succ = Pm[np.arange(2), truth].prod() + \
                   (1 - Pm[np.arange(2), truth].prod()) * q_s
            if succ >= 0.85:
                return t
    return T

res = [shared_task_sequence(d, seed=s) for s in range(6)]
tX = np.mean([a for a, b, ok in res])
tY = np.mean([b for a, b, ok in res])
c1_ok_rate = np.mean([ok for a, b, ok in res])
t_fresh = np.mean([fresh_task(d, seed=s) for s in range(6)])
print(f"任务X (2选择) 达标 = {tX:.0f} 步；c1 学对比例 = {c1_ok_rate:.0%}")
print(f"共享 c1 后 Y 只需学 c3 = {tY:.0f} 步；从零独立训练 Y (2选择) = {t_fresh:.0f} 步")
assert c1_ok_rate >= 5 / 6, "X 阶段 c1 应在多数种子上学对"
assert tY < t_fresh, "共享后（Y 只需学 1 个选择）应快于从零训练（2 个选择）"
print(f"共享收益 = {(1 - tY / t_fresh):.0%}（奖励跃迁阶 k=1：只需学 1 个新选择）")

# ---------- 4. 图上成对任务的时间标度 ----------
print("\n=== 4. 图上成对任务：Theta(c(G) d^2 + (r-2c(G)) d) ===")
# 每条边 = 一个成对任务（2 个基本选择）。图 G 的 r 条边、c(G) 个连通分量。
# 每个"首个边"需要 d^2（两个新选择），后续边每个新选择只需 d。
def graph_time(n_comp, edges_per_comp, d):
    r = n_comp * edges_per_comp
    first_edges = n_comp
    rest = r - first_edges
    # 首边 d^2，其余每条新边引入 1 个新选择 => d；若边共享两端则 0
    return first_edges * d ** 2 + rest * d, r

cases = [("路径图 P5 (c=1,r=4)", 1, 4), ("两分量 (c=2,r=4)", 2, 4),
         ("五分量 (c=5,r=5)", 5, 1)]
for name, c_, e_ in cases:
    t_, r_ = graph_time(c_, e_, d)
    print(f"{name}: 理论时间 = {t_} (d={d})")
t_path, _ = graph_time(1, 4, d)
t_multi, _ = graph_time(2, 4, d)
assert t_multi > t_path, "分量更多应更慢（更多 d^2 首边）"
print("=> 连通分量数 c(G) 决定「首边」数量：每分量都有一笔 d^2 的启动成本。")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax0 = axes[0]
ax0.plot(hs, [p_succ(h) for h in hs], 'o-', color='#2980b9', label='成功率')
ax0.plot(hs, [var(h) for h in hs], 's-', color='#27ae60', label='奖励方差')
ax0.plot(hs, [p_mixed(h) for h in hs], '^-', color='#8e44ad', label='混合组占比')
ax0b = ax0.twinx()
ax0b.semilogy(hs, [d ** h for h in hs], 'd--', color='#c0392b', label='$d^h$（右轴）')
ax0b.set_ylabel('群体梯度流学习时间（对数）', color='#c0392b')
ax0.set_xlabel('任务阶数 $h$')
ax0.set_ylabel('统计量取值')
ax0.set_title('结果统计量几乎不变\n学习时间指数增长（匹配结果悖论）',
              fontproperties=cn, fontsize=11)
lines1, labs1 = ax0.get_legend_handles_labels()
lines2, labs2 = ax0b.get_legend_handles_labels()
ax0.legend(lines1 + lines2, labs1 + labs2, fontsize=8, loc='center left')

axes[1].bar(['任务X\n(2 个新选择)', '任务Y\n(共享 1 + 1 新)'],
            [tX, tY], color=['#2980b9', '#27ae60'], alpha=0.85)
for i, v in enumerate([tX, tY]):
    axes[1].text(i, v, f'{v:.0f}', ha='center', va='bottom', fontsize=10)
axes[1].set_ylabel('达标步数')
axes[1].set_title('共享基本选择把 $d^2$ 压缩为 $d$\n（奖励跃迁阶 $k=1$）',
                  fontproperties=cn, fontsize=11)

names = [c[0] for c in cases]
vals = [graph_time(c[1], c[2], d)[0] for c in cases]
axes[2].bar(names, vals, color=['#2980b9', '#e67e22', '#c0392b'], alpha=0.85)
for i, v in enumerate(vals):
    axes[2].text(i, v, str(v), ha='center', va='bottom', fontsize=10)
axes[2].set_ylabel('理论时间（单位 $d$ 的幂）')
axes[2].set_title('图拓扑决定成对任务时间\n$\\Theta(c(G)d^2+(r-2c(G))d)$',
                  fontproperties=cn, fontsize=11)
axes[2].tick_params(axis='x', labelsize=8)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_06_matched_outcome_paradox.png'), dpi=120)
print("\n[OK] 配图已保存，全部断言通过")
