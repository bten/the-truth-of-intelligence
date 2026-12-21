# -*- coding: utf-8 -*-
"""
GPLinker（关系抽取）：五元组分解 + GlobalPointer 打分 + 交集约束解码
  S(sh,st,p,oh,ot) 直接枚举是 O(n l^4)，分解为
      S = S(sh,st) + S(oh,ot) + S(sh,oh | p) + S(st,ot | p)
  每一项都用一个 GlobalPointer 打分（token-pair 分类），预测时四条约束同时为正才输出。
  本脚本在手工构造的打分矩阵上跑一遍解码，量化约束筛选掉的假候选。

参考：苏剑林《GPLinker：基于GlobalPointer的实体关系联合抽取》
      https://spaces.ac.cn/archives/8888

运行：python ch21_gplinker_re.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

l, P = 10, 2
S_ss = np.zeros((l, l))
S_oo = np.zeros((l, l))
S_so = [np.zeros((l, l)) for _ in range(P)]      # (sh, oh | p)
S_st = [np.zeros((l, l)) for _ in range(P)]      # (st, ot | p)

# subject 实体：(0,1) 张三、(7,8) 李四；object 实体：(4,5) 北京、(2,3) 上海
S_ss[0, 1] = S_ss[7, 8] = 2.0
S_oo[4, 5] = S_oo[2, 3] = 2.0
# 实体头的假阳性
for i, j in [(2, 3), (5, 6), (9, 9)]:
    S_ss[i, j] = 0.5
for i, j in [(1, 2), (6, 7)]:
    S_oo[i, j] = 0.4

# 标注三元组：(sh, st, p, oh, ot)
GT = {(0, 1, 0, 4, 5), (7, 8, 1, 2, 3), (7, 8, 0, 4, 5)}
S_so[0][0, 4] = S_so[0][7, 4] = 2.0              # 籍贯：张三->北京，李四->北京
S_st[0][1, 5] = S_st[0][8, 5] = 2.0
S_so[1][7, 2] = 2.0                              # 任职：李四->上海
S_st[1][8, 3] = 2.0
# 关系头的假阳性
for i, j in [(0, 2), (1, 3)]:
    S_so[0][i, j] = 0.3
for i, j in [(2, 4)]:
    S_st[0][i, j] = 0.3
S_so[1][0, 2] = 0.3
S_st[1][8, 5] = 0.3

subjects = [(i, j) for i in range(l) for j in range(i, l) if S_ss[i, j] > 0]
objects = [(i, j) for i in range(l) for j in range(i, l) if S_oo[i, j] > 0]
print('实体头候选：subject %d 个 %s，object %d 个 %s'
      % (len(subjects), subjects, len(objects), objects))

cand = []
for p in range(P):
    for (sh, st) in subjects:
        for (oh, ot) in objects:
            if S_so[p][sh, oh] > 0 and S_st[p][st, ot] > 0:
                cand.append((sh, st, p, oh, ot))
print('交集约束后剩余三元组 %d 个：%s' % (len(cand), sorted(cand)))
tp = len(set(cand) & GT)
print('精确率 = %.4f，召回率 = %.4f' % (tp / len(cand), tp / len(GT)))
print('五元组暴力枚举量 n*l^2*(l+1)^2/4 = %.0f；分解后只需 %d；交集后 %d'
      % (P * l * l * (l + 1) ** 2 / 4, len(subjects) * len(objects) * P, len(cand)))

# 稀疏版多标签交叉熵恒等式：log(1+sum_N e^s) = a + log(1 - e^{b-a})
rng = np.random.default_rng(8888)
s_all = rng.normal(size=200)
pos_idx = rng.choice(200, 5, replace=False)
neg_idx = np.setdiff1d(np.arange(200), pos_idx)
a = np.log1p(np.exp(s_all).sum())
b = np.log(np.exp(s_all[pos_idx]).sum())
lhs = np.log1p(np.exp(s_all[neg_idx]).sum())
rhs = a + np.log1p(-np.exp(b - a))
print('稀疏版恒等式：直接计算 = %.10f，用 a、b 反算 = %.10f，差 = %.2e'
      % (lhs, rhs, abs(lhs - rhs)))

fig, ax = plt.subplots(2, 2, figsize=(10, 8.4))
for k, (M, title) in enumerate([(S_ss, 'S(sh,st)：subject 实体头'),
                                (S_oo, 'S(oh,ot)：object 实体头'),
                                (S_so[0], 'S(sh,oh | p=籍贯)')]):
    r, c = divmod(k, 2)
    im = ax[r, c].imshow(M, cmap='RdBu_r', vmin=-3, vmax=3)
    ax[r, c].set_xlabel('尾 / 对侧首位置')
    ax[r, c].set_ylabel('首位置')
    ax[r, c].set_title(title)
    plt.colorbar(im, ax=ax[r, c], fraction=0.046).ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, p: '%g' % v))

ax[1, 1].bar(['暴力五元组', '分解后候选', '交集解码'],
             [P * l * l * (l + 1) ** 2 / 4, len(subjects) * len(objects) * P,
              len(cand)], color=['tab:gray', 'tab:orange', 'tab:green'])
ax[1, 1].set_yscale('log')
ax[1, 1].yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%.0f' % v))
ax[1, 1].set_ylabel('候选数量（对数）')
ax[1, 1].set_title('两次收缩：枚举 -> 分解 -> 交集')
for x, v in enumerate([P * l * l * (l + 1) ** 2 / 4,
                       len(subjects) * len(objects) * P, len(cand)]):
    ax[1, 1].text(x, v * 1.15, '%.0f' % v, ha='center', fontsize=9)
ax[1, 1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_04_21_gplinker_re.png', dpi=130)
print('已保存 fig_04_21_gplinker_re.png')
