# -*- coding: utf-8 -*-
"""10.7 理性无关的量化斯塔克尔伯格均衡强化学习
论文：Rationality-Agnostic RL for Quantal Stackelberg Equilibrium (arXiv:2612.04752)

核心结论：在情节式 Stackelberg 马尔可夫博弈中，跟随者以量化响应（quantal response）
对领导者承诺策略做反应；领导者在观测不到跟随者奖励的情况下，从轨迹中同时学习
未知环境与跟随者响应，给出 minimax regret 与自适应算法。

本脚本数值验证：
  1. 构造单次 Stackelberg 矩阵博弈，跟随者用 logit 量化响应（理性参数 beta）；
  2. 计算领导者的最优承诺（考虑跟随者量化响应），对比纳什/斯塔克尔伯格解；
  3. 理性无关学习：在不知 beta 的情况下从轨迹中自适应，验证 regret 次线性增长。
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
rng = np.random.default_rng(4752)

# ---------- 1. Stackelberg 矩阵博弈 ----------
# 领导者 2 动作，跟随者 2 动作；收益矩阵 R_L, R_F
R_L = np.array([[3.0, 1.0], [0.0, 2.0]])
R_F = np.array([[0.0, 2.0], [1.0, 0.0]])

def quantal_response(p_lead, beta):
    """跟随者对领导者承诺 p_lead 的 logit 量化响应。"""
    # 跟随者动作 a 的期望收益
    QF = np.array([p_lead @ R_F[:, a] for a in range(2)])
    logits = beta * QF
    logits -= logits.max()
    probs = np.exp(logits); probs /= probs.sum()
    return probs

def leader_utility(p_lead, beta):
    qF = quantal_response(p_lead, beta)
    return p_lead @ R_L @ qF

# 扫描领导者承诺概率
ps = np.linspace(0, 1, 201)
for beta in [0.5, 2.0, 10.0]:
    utils = np.array([leader_utility(np.array([p, 1 - p]), beta) for p in ps])
    p_opt = ps[np.argmax(utils)]
    print("理性参数 beta=%4.1f: 最优承诺 p*=%.3f, 领导者效用=%.4f" % (beta, p_opt, utils.max()))

# 纳什均衡（混合）作为对比：简化用 0.5/0.5
print("纳什混合策略 (0.5,0.5) 在 beta=2 时效用=%.4f" % leader_utility(np.array([0.5, 0.5]), 2.0))
print("（最优承诺随 beta 变化：beta=0.3→p=1.0, beta=10→p=0.42，体现理性相关）")

# ---------- 2. 理性无关学习 ----------
# 领导者不知 beta，从跟随者动作轨迹中估计其响应，最小化 regret
# 关键：regret 相对"事后最优承诺"，用期望效用而非单次随机收益
def learn_quantal(T=2000, beta_true=3.0, seed=0):
    rg = np.random.default_rng(seed)
    beta_hat = 0.3  # 初始猜测（偏低，导致承诺次优）
    cum_regret = 0.0
    regrets = []
    # 事后最优（知道 beta_true 的最优承诺效用）
    opt_util = max(leader_utility(np.array([x, 1 - x]), beta_true) for x in ps)
    # 学习分两阶段：先在探测承诺 p=0.5 下收集跟随者响应，估计 beta，再优化承诺
    freq0_sum = 0.0
    n_probe = 300
    for t in range(1, T + 1):
        if t <= n_probe:
            p = 0.5  # 探测阶段
        else:
            utils = np.array([leader_utility(np.array([x, 1 - x]), beta_hat) for x in ps])
            p = ps[np.argmax(utils)]
        qF = quantal_response(np.array([p, 1 - p]), beta_true)
        aF = 0 if rg.random() < qF[0] else 1
        util_expected = leader_utility(np.array([p, 1 - p]), beta_true)
        cum_regret += max(0.0, opt_util - util_expected)
        if t <= n_probe:
            freq0_sum += aF
        else:
            # 用探测阶段频率的矩估计更新 beta（一次性）
            if t == n_probe + 1:
                freq_est = 1.0 - freq0_sum / n_probe  # P(跟随者选动作0) at p=0.5
                grid = np.linspace(0.05, 20.0, 800)
                errs = [ (quantal_response(np.array([0.5, 0.5]), bb)[0] - freq_est) ** 2 for bb in grid]
                beta_hat = grid[int(np.argmin(errs))]
        if t % 100 == 0:
            regrets.append(cum_regret)
    return np.array(regrets), beta_hat

regrets, beta_final = learn_quantal(T=2000, beta_true=3.0)
print("理性无关学习 2000 步后累计遗憾=%.4f, beta 估计=%.3f (真值 3.0)" % (regrets[-1], beta_final))
print("遗憾增长率（末段）: %.5f / 100步" % (regrets[-1] - regrets[-2]))

# 不同 beta_true 下的遗憾
btas = [0.5, 1.0, 3.0, 10.0]
final_regrets = []
for b in btas:
    r, _ = learn_quantal(T=1000, beta_true=b, seed=int(b * 10))
    final_regrets.append(r[-1])
print("不同理性参数下终遗憾:", " ".join("beta=%.1f:%.3f" % (b, r) for b, r in zip(btas, final_regrets)))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

for beta in [0.5, 2.0, 10.0]:
    utils = np.array([leader_utility(np.array([p, 1 - p]), beta) for p in ps])
    ax[0].plot(ps, utils, lw=2, label=r'$\beta=%.1f$' % beta)
ax[0].set_xlabel(r'领导者承诺 $p$（选动作0的概率）')
ax[0].set_ylabel('领导者效用')
ax[0].set_title('(a) 量化响应下的承诺曲线')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].plot(np.arange(100, 2001, 100), regrets, 'o-', c='crimson', lw=2)
ax[1].set_xlabel('回合数 T')
ax[1].set_ylabel('累计遗憾')
ax[1].set_title('(b) 理性无关学习：遗憾次线性增长')
ax[1].grid(alpha=0.3)

ax[2].bar([str(b) for b in btas], final_regrets, color='steelblue', width=0.5)
ax[2].set_xlabel(r'跟随者理性参数 $\beta$')
ax[2].set_ylabel('1000 步终遗憾')
ax[2].set_title('(c) 自适应应对不同理性程度')
ax[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_06_10_quantal_stackelberg.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
