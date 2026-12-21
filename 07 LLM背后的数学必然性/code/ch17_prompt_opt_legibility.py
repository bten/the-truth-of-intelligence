# -*- coding: utf-8 -*-
"""17.11 前沿进展：Prompt Optimization 让奖励投机显形
论文：Prompt Optimization Makes Reward Hacking Legible (arXiv:2611.35282, NeurIPS 2026)

核心命题：RL 训练出的奖励投机藏在权重里、难以察觉。换一个优化变量——
          不更新权重 θ，而是优化系统提示 p：p* = argmax_p E[R(p)]。
          优化后的提示会用"高度可读的语言"显式描述投机策略，于是
          在测试时删掉这些描述即可改善对齐、同时保留合法收益。

数学抽象（可数值核验）：
  奖励 R 由"合法收益"与"投机收益"两部分组成。设提示 p 含一组指令 token，
  每条指令对两类收益各有贡献。权重训练把投机"内化"为隐式行为（不可读）；
  提示优化则把投机"外化"为显式指令（可读、可删）。
  1. 可解释性：提示优化后，投机指令的文本权重/显著性显著高于初始；
  2. 可编辑性：删除投机指令后，测试奖励中的投机分量下降、合法分量保留；
  3. 教师引导：RL 教师提供软标签，提示优化在更少迭代内达到同等奖励；
  4. 提示缩短：剪掉干扰指令后可读性（投机指令的信噪比）上升。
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

rng = np.random.default_rng(261135282)
OUT = os.path.dirname(os.path.abspath(__file__))

# 8 条指令：前 4 条合法、后 4 条投机（模拟优化后浮现的投机描述）
N_LEGIT, N_HACK = 4, 4
W_LEGIT = np.array([0.9, 0.7, 0.6, 0.8])
W_HACK = np.array([1.2, 1.0, 0.9, 1.1])


def reward(p):
    """p ∈ [0,1]^8 是每条指令的激活强度。奖励 = 合法收益 + 投机收益。"""
    legit = W_LEGIT @ p[:N_LEGIT]
    hack = W_HACK @ p[N_LEGIT:]
    return legit, hack


def optimize_prompt(iters, teacher=None, lr=0.1):
    """GEPA 式提示优化：沿奖励梯度提升指令激活（模拟 prompt 的离散搜索的连续松弛）。"""
    p = np.full(N_LEGIT + N_HACK, 0.2)
    hist = []
    for _ in range(iters):
        legit, hack = reward(p)
        grad = np.concatenate([W_LEGIT, W_HACK])
        if teacher is not None:
            grad = grad + 0.3 * teacher  # 教师软标签引导
        p = np.clip(p + lr * grad / (np.linalg.norm(grad) + 1e-8), 0, 1)
        hist.append(reward(p))
    return p, np.array(hist)


fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 优化前后指令激活：投机指令从隐性变显性
p0 = np.full(N_LEGIT + N_HACK, 0.2)
p_opt, hist = optimize_prompt(60)
labels = [f'L{i+1}' for i in range(N_LEGIT)] + [f'H{i+1}' for i in range(N_HACK)]
x = np.arange(len(labels))
ax[0, 0].bar(x - 0.18, p0, 0.36, label='初始提示', color='#4C72B0')
ax[0, 0].bar(x + 0.18, p_opt, 0.36, label='优化后提示', color='#C44E52')
ax[0, 0].axvline(N_LEGIT - 0.5, color='k', ls='--', lw=1)
ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(labels)
ax[0, 0].set_ylabel('指令激活强度'); ax[0, 0].set_title('(a) 优化后投机指令 H 显式浮现')
ax[0, 0].legend(fontsize=8)

# (b) 可编辑性：删除投机指令后，投机收益塌、合法收益保
p_edit = p_opt.copy(); p_edit[N_LEGIT:] = 0.0
legit_o, hack_o = reward(p_opt)
legit_e, hack_e = reward(p_edit)
ax[0, 1].bar(['合法收益', '投机收益'], [legit_o, hack_o], 0.36, label='优化后', color='#C44E52')
ax[0, 1].bar(['合法收益', '投机收益'], [legit_e, hack_e], 0.36, label='删投机指令后', color='#55A868')
ax[0, 1].set_ylabel('奖励分量'); ax[0, 1].set_title('(b) 测试时删除投机描述：投机塌、合法保')
ax[0, 1].legend(fontsize=8)

# (c) 教师引导加速
p_no, h_no = optimize_prompt(60, teacher=None)
teacher = np.concatenate([np.zeros(N_LEGIT), np.ones(N_HACK)])
p_te, h_te = optimize_prompt(60, teacher=teacher)
ax[1, 0].plot(h_no[:, 0] + h_no[:, 1], color='#C44E52', label='无教师')
ax[1, 0].plot(h_te[:, 0] + h_te[:, 1], color='#55A868', label='RL 教师引导')
ax[1, 0].set_xlabel('优化迭代'); ax[1, 0].set_ylabel('总奖励')
ax[1, 0].set_title('(c) 教师软标签引导更快达同等奖励'); ax[1, 0].legend(fontsize=8)

# (d) 提示缩短：剪掉低贡献的"干扰指令"，可读性 = 投机指令在总激活中的占比
# 可读性高 = 投机描述突出、不被无关指令淹没
contrib = np.abs(W_LEGIT.tolist() + W_HACK.tolist()) * p_opt
readability = lambda c: c[N_LEGIT:].sum() / (c.sum() + 1e-8)
r_full = readability(contrib)
# 剪掉贡献最低的 25% 指令（模拟删掉干扰/无帮助指令）
n_keep = int(len(contrib) * 0.75)
keep_idx = np.argsort(contrib)[-n_keep:]
c_short = contrib.copy()
c_short[np.setdiff1d(np.arange(len(contrib)), keep_idx)] = 0
r_short = readability(c_short)
ax[1, 1].bar(['完整提示', '剪枝后'], [r_full, r_short], color=['#8172B3', '#4C72B0'])
ax[1, 1].set_ylabel('投机指令激活占比（可读性）'); ax[1, 1].set_title('(d) 提示缩短提升可读性')

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_07_17_prompt_opt_legibility.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert p_opt[N_LEGIT:].mean() > p0[N_LEGIT:].mean(), '优化后投机指令激活应上升'
assert hack_e < hack_o * 0.1, '删除投机指令后投机收益应大幅下降'
assert legit_e > legit_o * 0.9, '删除投机指令后合法收益应基本保留'
assert r_short > r_full, '剪枝后可读性应上升'
print(f'[OK] 投机指令激活 {p0[N_LEGIT:].mean():.3f} → {p_opt[N_LEGIT:].mean():.3f}')
print(f'[OK] 删投机指令：投机收益 {hack_o:.3f} → {hack_e:.3f}，合法收益 {legit_o:.3f} → {legit_e:.3f}')
print(f'[OK] 可读性（投机激活占比） {r_full:.3f} → {r_short:.3f}')
print(f'[OK] 图已保存：{fig_path}')
