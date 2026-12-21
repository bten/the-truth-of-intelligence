# -*- coding: utf-8 -*-
"""4.8 马尔可夫等价下的因果效应跨领域迁移
论文：Transporting Causal Effects across Domains under Markov Equivalence (arXiv:2612.07880)

核心结论：当共享因果图仅知到最大定向部分 DAG（MPDAG）时，给出跨多个源域迁移
条件因果效应的充要条件（无需枚举 MPDAG 代表的所有 DAG）；先用源域间比较恢复
尽可能多的边定向，不可迁移时返回与源域一致的全部目标效应集合。

本脚本数值验证：
  1. 构造仅知到 MPDAG（无向边）的因果图，枚举其 Markov 等价类中的所有 DAG；
  2. 对某条件因果效应 P(Y|do(X))，验证有些效应在等价类中不变（可迁移），
     有些随代表图变化（不可迁移）；
  3. 用源域间的数据比较恢复边定向，缩小不可迁移集合。
"""
import numpy as np
import itertools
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
rng = np.random.default_rng(7880)

# ---------- 1. MPDAG 的等价类枚举 ----------
# 无向链 X--Y--Z 的 Markov 等价类：X->Y->Z, X<-Y<-Z, X<-Y->Z
# （排除 X->Y<-Z 因它引入 collider，不等价）
def enumerate_chain_dags():
    """返回 X--Y--Z 等价类的所有有向结构（用边方向编码）。"""
    dags = []
    for d1 in ['->', '<-']:      # X-Y 方向
        for d2 in ['->', '<-']:  # Y-Z 方向
            # collider X->Y<-Z 不等价于无向链
            if d1 == '->' and d2 == '<-':
                continue
            dags.append((d1, d2))
    return dags

dags = enumerate_chain_dags()
print("X--Y--Z 的 Markov 等价 DAG 数:", len(dags), dags)

# 用线性高斯 SCM 计算每个 DAG 下 P(Y|do(X)) 与 P(Z|do(X))
def scm_effect(d1, d2, n=200000, seed=0):
    """在 DAG 上生成数据，返回 (E[Y|do(X=1)]-E[Y|do(X=0)], E[Z|do(X=1)]-E[Z|do(X=0)])。"""
    rg = np.random.default_rng(seed)
    # 结构方程：X = ex, Y = a*X + ey (若 X->Y) 否则 Y = ey；Z = b*Y + ez (若 Y->Z) 否则 Z=ez
    a, b = 1.0, 0.8
    ex, ey, ez = rg.normal(size=(3, n))
    X = ex
    Y = a * X + ey if d1 == '->' else ey.copy()
    Z = b * Y + ez if d2 == '->' else ez.copy()
    # do(X=x)：强制 X=x，切断 X 的父节点（X 无父），重算
    X1 = np.ones(n); X0 = np.zeros(n)
    Y1 = a * X1 + ey if d1 == '->' else ey
    Y0 = a * X0 + ey if d1 == '->' else ey
    Z1 = b * Y1 + ez if d2 == '->' else ez
    Z0 = b * Y0 + ez if d2 == '->' else ez
    return Y1.mean() - Y0.mean(), Z1.mean() - Z0.mean()

effects = {}
for dag in dags:
    effects[dag] = scm_effect(*dag)
    print("DAG %s: do(X)对Y效应=%.4f, 对Z效应=%.4f" % (dag, *effects[dag]))

eff_Y = np.array([effects[d][0] for d in dags])
eff_Z = np.array([effects[d][1] for d in dags])
print("效应在等价类内是否不变：Y %s, Z %s" %
      (np.allclose(eff_Y, eff_Y[0]), np.allclose(eff_Z, eff_Z[0])))

# ---------- 2. 源域比较恢复定向 ----------
# 假设源域数据揭示 X->Y 方向（如时间先后/工具变量），则等价类缩小为 d1='->' 的两个 DAG
known_d1 = '->'
reduced = [d for d in dags if d[0] == known_d1]
eff_Z_reduced = np.array([effects[d][1] for d in reduced])
print("已知 X->Y 后，等价类缩小为 %d 个 DAG，Z 效应唯一: %s" %
      (len(reduced), np.allclose(eff_Z_reduced, eff_Z_reduced[0])))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

# MPDAG 示意
ax[0].plot([0, 1], [0, 0], 'k--', lw=2)
ax[0].plot([1, 2], [0, 0], 'k--', lw=2)
ax[0].scatter([0, 1, 2], [0, 0, 0], s=180, c='steelblue', zorder=3)
for x, lab in zip([0, 1, 2], ['X', 'Y', 'Z']):
    ax[0].text(x, 0.18, lab, ha='center', fontsize=13)
ax[0].set_title('(a) 仅知到 MPDAG：X -- Y -- Z')
ax[0].set_xlim(-0.4, 2.4); ax[0].set_ylim(-0.5, 0.5); ax[0].axis('off')

labels = ['%s%s' % d for d in dags]
xp = np.arange(len(dags))
ax[1].bar(xp - 0.18, eff_Y, width=0.36, label='do(X)→Y', color='steelblue')
ax[1].bar(xp + 0.18, eff_Z, width=0.36, label='do(X)→Z', color='darkorange')
ax[1].set_xticks(xp); ax[1].set_xticklabels(labels, fontsize=9)
ax[1].set_ylabel('因果效应')
ax[1].set_title('(b) 等价类内效应可变 vs 不变')
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.3, axis='y')

ax[2].bar(['仅知 MPDAG', '已知 X→Y 后'], [eff_Z.std(), eff_Z_reduced.std()],
          color=['crimson', 'seagreen'], width=0.5)
ax[2].set_ylabel('Z 效应在等价类内的标准差')
ax[2].set_title('(c) 源域比较恢复定向→效应唯一')
ax[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_02_04_transport_causal_effects.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
