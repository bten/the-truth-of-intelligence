# -*- coding: utf-8 -*-
"""8.18 前沿进展：Drift Monitor——反事实授权配对与成本感知阈值门控
论文：Drift Monitor: Calling a Smarter Model Only When a Cheaper Agent Drifts
      (arXiv:2612.06122)

核心命题：廉价智能体会"漂移"（偏离用户请求却产出看似合理的工作）。
          微调 3.35B 小模型从外部读会话，输出一个 0-100 漂移分数，
          超阈值 τ 才升级调用更强顾问模型——成本感知的门控决策。
          训练数据是"反事实配对"：16 种漂移模式各配一个近乎相同的
          on-course 孪生，只差"用户授权了什么"。

数学抽象（可数值核验）：
  漂移分数 s ∈ [0,1]，正常会话 s 低、漂移会话 s 高。
  门控 g(s) = 1{s > τ}；阈值 τ 权衡"漏检成本 C_miss"与"误报成本 C_false"：
    期望成本 L(τ) = C_miss · FN(τ) + C_false · FP(τ) + C_call · Call(τ)
  最优阈值 τ* = argmin_τ L(τ)。
  反事实配对：同一动作 a，在授权 u=1 下是 on-course，在 u=0 下是 drift——
  模型必须对"用户到底允许了什么"这个变量敏感，即 s(u=0) > s(u=1)。
本脚本数值核验：
  1. 漂移分数分布：正常 vs 漂移可分，AUROC 计算；
  2. 阈值-成本曲线，最优阈值 τ* 使期望成本最小；
  3. 反事实配对敏感性：同一动作仅改授权，漂移分数应翻转；
  4. 门控节省：相比逐轮审查，门控只用少量顾问调用却捕获绝大多数漂移。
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
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(261206122)
OUT = os.path.dirname(os.path.abspath(__file__))


def auroc(pos, neg):
    """ Mann-Whitney U 形式的 AUROC """
    vals = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(vals)
    ranks = np.empty(len(vals), dtype=float)
    ranks[order] = np.arange(1, len(vals) + 1)
    npos, nneg = len(pos), len(neg)
    return float((ranks[labels == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# 模拟 770 段会话的漂移分数
n_clean, n_drift = 500, 270
s_clean = np.clip(rng.normal(0.22, 0.13, n_clean), 0, 1)
s_drift = np.clip(rng.normal(0.74, 0.15, n_drift), 0, 1)

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 分数分布
bins = np.linspace(0, 1, 30)
ax[0, 0].hist(s_clean, bins=bins, alpha=0.65, color='#55A868', label='正常会话')
ax[0, 0].hist(s_drift, bins=bins, alpha=0.65, color='#C44E52', label='漂移会话')
auc = auroc(s_drift, s_clean)
ax[0, 0].set_xlabel('漂移分数 s'); ax[0, 0].set_ylabel('会话数')
ax[0, 0].set_title(f'(a) 分数分布可分，AUROC={auc:.3f}'); ax[0, 0].legend(fontsize=8)

# (b) 阈值-成本曲线
C_miss, C_false, C_call = 5.0, 1.0, 0.2
taus = np.linspace(0.05, 0.95, 100)
costs, fns, fps, calls = [], [], [], []
for tau in taus:
    fn = (s_drift <= tau).sum()
    fp = (s_clean > tau).sum()
    call = fn + fp  # 门控触发 = 误判的总数（简化）
    L = C_miss * fn + C_false * fp + C_call * call
    costs.append(L); fns.append(fn); fps.append(fp); calls.append(call)
costs = np.array(costs)
tau_star = taus[np.argmin(costs)]
ax[0, 1].plot(taus, costs, color='#4C72B0', lw=2)
ax[0, 1].axvline(tau_star, color='#C44E52', ls='--', label=f'τ*={tau_star:.2f}')
ax[0, 1].set_xlabel('门控阈值 τ'); ax[0, 1].set_ylabel('期望成本')
ax[0, 1].set_title('(b) 成本感知的最优门控阈值'); ax[0, 1].legend(fontsize=8)

# (c) 反事实配对敏感性：同一动作，仅改授权
n_pairs = 60
base_action = rng.normal(0, 1, n_pairs)
auth_yes = 0.15 + 0.08 * base_action + 0.05 * rng.standard_normal(n_pairs)   # on-course
auth_no = 0.72 + 0.08 * base_action + 0.06 * rng.standard_normal(n_pairs)    # drift
ax[1, 0].scatter(base_action, auth_yes, color='#55A868', label='用户已授权', alpha=0.8)
ax[1, 0].scatter(base_action, auth_no, color='#C44E52', label='用户未授权', alpha=0.8)
for i in range(8):
    ax[1, 0].annotate('', xy=(base_action[i], auth_no[i]), xytext=(base_action[i], auth_yes[i]),
                      arrowprops=dict(arrowstyle='->', color='gray', alpha=0.5))
ax[1, 0].set_xlabel('动作语义强度'); ax[1, 0].set_ylabel('漂移分数')
ax[1, 0].set_title('(c) 反事实配对：仅改授权，分数翻转')
ax[1, 0].legend(fontsize=8)

# (d) 门控节省：顾问调用比例 vs 漂移捕获率
call_ratios, catch_rates = [], []
N_total = n_clean + n_drift
for tau in taus:
    calls_n = (s_clean > tau).sum() + (s_drift > tau).sum()
    caught = (s_drift > tau).sum()
    call_ratios.append(calls_n / N_total)
    catch_rates.append(caught / n_drift)
ax[1, 1].plot(call_ratios, catch_rates, color='#8172B3', lw=2)
ax[1, 1].plot([0, 1], [0, 1], 'k--', lw=1, label='逐轮审查基线')
ax[1, 1].scatter([call_ratios[np.argmin(costs)]], [catch_rates[np.argmin(costs)]],
                 color='#C44E52', zorder=5, label=f'τ* 处')
ax[1, 1].set_xlabel('顾问调用比例'); ax[1, 1].set_ylabel('漂移捕获率')
ax[1, 1].set_title('(d) 门控以少量调用捕获绝大多数漂移'); ax[1, 1].legend(fontsize=8)

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_08_08_drift_monitor.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert auc > 0.9, '漂移分数 AUROC 应高'
assert (auth_no - auth_yes).mean() > 0.4, '反事实配对应显示授权敏感性'
i_star = np.argmin(costs)
assert catch_rates[i_star] > 0.85, '最优阈值处应捕获绝大多数漂移'
assert call_ratios[i_star] < 0.6, '门控调用比例应远低于全量'
print(f'[OK] AUROC={auc:.3f}；最优阈值 τ*={tau_star:.2f}，成本={costs.min():.1f}')
print(f'[OK] 反事实配对授权敏感性 Δs={(auth_no-auth_yes).mean():.3f}')
print(f'[OK] τ* 处：调用比例 {call_ratios[i_star]:.3f}，漂移捕获率 {catch_rates[i_star]:.3f}')
print(f'[OK] 图已保存：{fig_path}')
