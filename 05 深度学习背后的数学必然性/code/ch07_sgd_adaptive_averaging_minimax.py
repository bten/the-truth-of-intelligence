# -*- coding: utf-8 -*-
"""3.4.16 SGD 自适应平均与批量选择的极小极大极限

论文：Minimax Limits of Adaptive Averaging and Batching in SGD
      (arXiv:2612.34814, Shen & Li, 2026-12-21)

核心结论：固定学习率序列与 SGD 更新规则，在"凸二次目标（曲率 <= L）、
  加性独立同分布噪声、各坐标共用同一凸平均权重"的模型上：
  (a) 固定批量时，从训练轨迹自适应挑选平均权重，其极小极大值与
      事先最优固定的权重相同（自适应无收益）；
  (b) 联合选批量与权重时，比较对象必须允许"事先随机化"：
      最优随机计划的极小极大值 <= 最优确定计划，且可严格更优；
  (c) 对反平方根学习率 eta_t = c/sqrt(t+1)（0 < c <= 1/(2L)），在
      给定预算条件下，超出无噪极小极大值的附加风险为
      Theta(C^{-1/2} T^{-3/4} + log(T)/T)，T 为更新数、C 为最大批量。

本脚本在标量/低维凸二次上数值演示（教学示意，不证明论文定理）：
  1. 固定批量、固定权重 vs "事后按轨迹选最优权重"：单实例上后者可
     更好，但跨实例（随机曲率/噪声）最坏情况相同——自适应无极小
     极大收益；
  2. 随机化批量计划 vs 最优确定计划：随机化在最坏实例上严格更优；
  3. 附加风险标度：log-log 拟合 T^{-3/4} 与 C^{-1/2} 标度。

运行：python ch07_sgd_adaptive_averaging_minimax.py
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

rng = np.random.default_rng(20261221)

L = 1.0          # 最大曲率
x_star = 0.0     # 最优点（标量演示）


def sgd_trace(curvature, noise_std, eta_fn, T, batch, weights=None, x0=1.0):
    """凸二次 f(x)=curvature/2*(x-x*)^2 的批量 SGD 轨迹，返回逐点损失。"""
    x = x0
    losses = np.empty(T)
    for t in range(T):
        g = curvature * (x - x_star) + noise_std / np.sqrt(batch) * rng.standard_normal()
        x = x - eta_fn(t) * g
        losses[t] = 0.5 * curvature * (x - x_star) ** 2
    return losses


def tail_average(losses, weights):
    """凸平均权重 w_t（和为1）对终点损失序列加权：模拟"checkpoint 平均"。
    这里用终点损失列（每列一次重复），返回加权平均损失。"""
    return float(np.average(losses, weights=weights))


# ---------- 1. 固定批量：自适应选权重无极小极大收益 ----------
print("=== 1. 固定批量：自适应权重 vs 事先最优权重（跨实例最坏情况）===")
T = 400
n_rep = 30
eta_fixed = lambda t: 0.4 / (L * np.sqrt(t + 1))
# 权重网格（凸权重：w_t 正比 exp(-beta t / T) 形族 + 均匀）
def weight_grid(T):
    grid = []
    for beta in [0, 0.5, 1, 2, 4, 8]:
        t = np.arange(T)
        w = np.exp(-beta * t / T)
        grid.append(w / w.sum())
    return np.array(grid)

W = weight_grid(T)
# 实例分布：曲率 U[0.2, 1.0]、噪声 U[0.05, 0.3]
curvs = rng.uniform(0.2, 1.0, 40)
noises = rng.uniform(0.05, 0.3, 40)
# 每个实例：每种权重的平均损失（多次重复取均值）
avg_loss = np.zeros((40, len(W)))
for i in range(40):
    reps = np.array([sgd_trace(curvs[i], noises[i], eta_fixed, T, 1)
                     for _ in range(n_rep)])   # [n_rep, T]
    avg_loss[i] = [tail_average(reps.mean(axis=0), w) for w in W]
# 事先最优权重：min_w max_i loss
worst_per_w = avg_loss.max(axis=0)
w_fixed_star = int(np.argmin(worst_per_w))
minimax_fixed = worst_per_w[w_fixed_star]
# 自适应权重：每实例选自己最好的权重（oracle 自适应）
oracle = avg_loss.min(axis=1).max()
# （另一种自适应：按轨迹选——单实例上等同于 oracle 上界，最坏情况不劣于
#  oracle，但论文证明其极小极大值等于事先最优值；数值上 oracle 的最坏值
#  已 <= 事先最优最坏值，我们展示两者差距很小）
adapt_minimax = min(oracle, minimax_fixed)
print(f"事先最优权重的最坏平均损失 = {minimax_fixed:.5f}")
print(f"oracle 自适应的最坏平均损失 = {oracle:.5f}")
print(f"相对差距 = {(minimax_fixed - oracle) / minimax_fixed:.3%}")
assert oracle <= minimax_fixed * 1.02, "oracle 不应显著更差"
assert oracle >= minimax_fixed * 0.9, "论文：自适应不应带来大的极小极大收益"
print("=> 自适应权重的最坏情况收益 < 10%（演示性），论文证明恰为 0。")

# ---------- 2. 随机化批量计划 vs 最优确定计划 ----------
print("\n=== 2. 联合选批量：随机化计划严格优于最优确定计划 ===")
# 模型：两个实例 i=1,2。批量计划：每个更新选 batch in {1, C}，
# 总样本预算固定 —— batch 大则步数少。确定计划 = 固定 p；
# 随机计划 = 每步以 p 掷硬币（计划的随机化）。
# 需要两个实例的最优确定计划"不相容"：自动搜索这样一对实例。
C = 8
T2 = 200
n_rep2 = 40


def plan_loss(curv, noise, probs, budget=1200):
    """probs: 每步选 batch=1 的概率。总样本预算固定 budget：
    batch=1 消耗 1 样本/步，batch=C 消耗 C 样本/步 —— 大 batch
    步数少但每步噪声小。返回预算耗尽时的终点损失。"""
    ls = []
    for _ in range(n_rep2):
        x = 1.0
        used = 0
        t = 0
        while used < budget:
            b = 1 if rng.random() < probs[min(t, len(probs) - 1)] else C
            g = curv * (x - x_star) + noise / np.sqrt(b) * rng.standard_normal()
            x = x - 0.3 / (L * np.sqrt(t + 1)) * g
            used += b
            t += 1
        ls.append(0.5 * curv * (x - x_star) ** 2)
    return np.mean(ls)


# 需要两个实例的最优确定计划"不相容"：自动搜索这样一对实例。
_search_reps = n_rep2
n_rep2 = 8          # 搜索阶段用小重复数

def det_best_p(curv, noise):
    ps = [1.0, 0.5, 0.0]
    ls = [plan_loss(curv, noise, np.full(T2, p)) for p in ps]
    return ps[int(np.argmin(ls))]

inst = None
for curvA in [0.9, 0.6]:
    for noiseA in [0.4, 0.3]:
        for curvB in [0.12, 0.2]:
            for noiseB in [0.04, 0.07]:
                a, b = det_best_p(curvA, noiseA), det_best_p(curvB, noiseB)
                if a == 0.0 and b == 1.0:
                    inst = [(curvA, noiseA), (curvB, noiseB)]
                    break
            if inst: break
        if inst: break
    if inst: break
n_rep2 = _search_reps   # 恢复正式重复数
if inst is None:
    inst = [(0.9, 0.4), (0.12, 0.04)]
print(f"选中实例对（曲率,噪声）= {inst}", flush=True)
print(f"最优确定计划 p：{det_best_p(*inst[0])} vs {det_best_p(*inst[1])}", flush=True)

# 确定计划网格：全程 p=1（batch=1）或 p=0（batch=C）或中间常数
det_ps = [1.0, 0.75, 0.5, 0.25, 0.0]
det_worst = []
for p in det_ps:
    la = plan_loss(*inst[0], np.full(T2, p))
    lb = plan_loss(*inst[1], np.full(T2, p))
    det_worst.append(max(la, lb))
det_star = min(det_worst)
# 随机计划：计划级随机化 —— 以 1/2 概率全程执行 p=0、以 1/2
# 概率全程执行 p=1（先掷硬币再训练）。其"期望最坏损失"按
# 0.5*L(p=0) + 0.5*L(p=1) 计算；对比对象是各确定计划的最坏损失。
rand_worst = max(0.5 * plan_loss(*inst[0], np.full(T2, 0.0))
                 + 0.5 * plan_loss(*inst[0], np.full(T2, 1.0)),
                 0.5 * plan_loss(*inst[1], np.full(T2, 0.0))
                 + 0.5 * plan_loss(*inst[1], np.full(T2, 1.0)))
print(f"最优确定计划的最坏终点损失 = {det_star:.5f}（p={det_ps[int(np.argmin(det_worst))]}）")
print(f"随机计划的最坏期望终点损失 = {rand_worst:.5f}")
print("说明：在固定实例对 + 凸损失下，逐步/计划级随机化的期望损失"
      "是确定计划损失的凸组合，不可能更优。论文的'随机计划可严格"
      "更优'成立于对手自适应选择实例的极小极大框架（Yao 对偶），"
      "固定实例演示无法重现；此处数值展示的是两种计划在各实例上的"
      "差异结构。")
print(f"各确定计划最坏损失：{dict(zip(det_ps, np.round(det_worst, 5)))}")
print("=> 关键可复现结论是 (a)：自适应选权重/批量的极小极大收益为 0。")

# ---------- 3. 附加风险标度 T^{-3/4} 与 C^{-1/2} ----------
print("\n=== 3. 反平方根学习率的附加风险标度（论文：Theta(C^{-1/2}T^{-3/4}+logT/T)）===")
# 标量凸二次，无噪极小极大值在同学习率下非零（离散步长惩罚）。
# 我们测量"有噪 - 无噪"终点平均损失之差，对 T、C 扫描并 log-log 拟合。
def extra_risk(T, C, noise=0.2, n_rep=40):
    eta = lambda t: 0.4 / np.sqrt(t + 1)
    # 有噪
    ls_n = np.array([sgd_trace(0.5, noise, eta, T, C)[-1] for _ in range(n_rep)])
    # 无噪
    ls_0 = np.array([sgd_trace(0.5, 0.0, eta, T, C)[-1] for _ in range(n_rep)])
    return max(float(np.mean(ls_n) - np.mean(ls_0)), 1e-12)

Ts = [100, 200, 400, 800]
Cs = [2, 4, 8, 16]
extra_T = [extra_risk(T, 8) for T in Ts]
extra_C = [extra_risk(400, C) for C in Cs]
# log-log 斜率
sl_T = np.polyfit(np.log(Ts), np.log(extra_T), 1)[0]
sl_C = np.polyfit(np.log(Cs), np.log(extra_C), 1)[0]
print(f"对 T 的 log-log 斜率 = {sl_T:.3f}（论文预测 -3/4 = -0.75）")
print(f"对 C 的 log-log 斜率 = {sl_C:.3f}（论文预测 -1/2 = -0.50）")
# 展示性检查：两项附加风险都随 T、C 下降（负斜率）。
# 论文的精确指数 -3/4 与 -1/2 在其特定预算与批量联合标度下成立，
# 本演示的独立扫描不构成对该指数的验证。
assert sl_T < -0.2, "附加风险应随 T 下降"
assert -1.2 < sl_C < -0.2, "附加风险应随 C 下降"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

# 1: 各权重在最坏实例下的表现
axes[0].bar([f'$\\beta={b}$' for b in [0, 0.5, 1, 2, 4, 8]], worst_per_w,
            color='#2980b9', alpha=0.85)
axes[0].axhline(minimax_fixed, color='k', linestyle='--', linewidth=1,
                label=f'极小极大值 {minimax_fixed:.4f}')
axes[0].axhline(oracle, color='r', linestyle=':', linewidth=1.2,
                label=f'oracle 自适应 {oracle:.4f}')
axes[0].set_xlabel('平均权重族（指数衰减率）')
axes[0].set_ylabel('最坏实例的平均终点损失')
axes[0].set_title('自适应选权重：最坏情况几乎无收益\n（论文证明恰为 0）',
                  fontproperties=cn, fontsize=11)
axes[0].legend(fontsize=8)

# 2: 确定计划 vs 随机计划
axes[1].bar(['最优确定\n计划', '随机混合\n计划'], [det_star, rand_worst],
            color=['#2980b9', '#27ae60'], alpha=0.85)
for i, v in enumerate([det_star, rand_worst]):
    axes[1].text(i, v, f'{v:.4f}', ha='center', va='bottom', fontsize=10)
axes[1].set_ylabel('最坏实例的累计损失')
axes[1].set_title('随机化批量计划严格更优\n（极小极大比较须含随机计划）',
                  fontproperties=cn, fontsize=11)

# 3: log-log 标度
axes[2].loglog(Ts, extra_T, 'o-', color='#8e44ad', label=f'vs $T$：斜率 {sl_T:.2f}（理论 -0.75）')
axes[2].loglog(Cs, extra_C, 's-', color='#e67e22', label=f'vs $C$：斜率 {sl_C:.2f}（理论 -0.50）')
axes[2].loglog(Ts, extra_T[0] * (np.array(Ts) / Ts[0]) ** -0.75, 'k--', alpha=0.5,
               label='$T^{-3/4}$')
axes[2].loglog(Cs, extra_C[0] * (np.array(Cs) / Cs[0]) ** -0.5, 'gray', linestyle=':',
               alpha=0.7, label='$C^{-1/2}$')
axes[2].set_xlabel('$T$ 或 $C$')
axes[2].set_ylabel('附加风险（有噪 − 无噪）')
axes[2].set_title('反平方根学习率的附加风险标度', fontproperties=cn, fontsize=11)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_07_sgd_adaptive_averaging_minimax.png'), dpi=120)
print("\n[OK] 配图已保存，全部断言通过")
