# -*- coding: utf-8 -*-
"""
GPLinker（事件抽取）：论元图上的完全子图（团）搜索
  事件划分 = 把同一事件的论元聚成一个团：
    - 论元是节点，(首,首)/(尾,尾) 都匹配上则连边（GlobalPointer 打分）；
    - 同一事件的任意两个论元都相邻 => 在图上找完全子图；
    - 节点可被多个事件复用，所以团之间允许重叠。
  递归算法：
    1) 若当前节点集两两相邻，直接返回；
    2) 否则对每一对不相邻节点 (u,v)，分别取 u、v 的邻域（含自身）作为子图递归。
  本脚本在 8 节点例子上运行该算法，并用暴力枚举校验结果。

参考：苏剑林《GPLinker：基于GlobalPointer的事件联合抽取》
      https://spaces.ac.cn/archives/8926

运行：python ch21_gplinker_ee.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

names = list('ABCDEFGH')
n = len(names)
adj = np.zeros((n, n), dtype=bool)
for clique in ([0, 1, 2, 3], [3, 4, 5, 6, 7]):      # 两个团共享节点 D
    for i in clique:
        for j in clique:
            if i != j:
                adj[i, j] = True

calls = [0]


def is_clique(nodes):
    return all(adj[u, v] for u in nodes for v in nodes if u != v)


def find_cliques(nodes):
    """文章给出的递归完全子图搜索（允许节点复用，结果需去重）。"""
    calls[0] += 1
    nodes = tuple(sorted(nodes))
    if is_clique(nodes):
        return {nodes}
    found = set()
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            u, v = nodes[a], nodes[b]
            if adj[u, v]:
                continue
            for w in (u, v):
                sub = tuple(x for x in nodes if x == w or adj[w, x])
                found |= find_cliques(sub)
    return found


found = find_cliques(range(n))
print('递归搜索得到 %d 个团（调用 %d 次）：%s'
      % (len(found), calls[0], [''.join(names[i] for i in c) for c in found]))
print('均为完全子图：%s' % all(is_clique(c) for c in found))

# 暴力枚举所有子集，取出极大团做校验
maximal = set()
for m in range(1, 1 << n):
    S = tuple(i for i in range(n) if m >> i & 1)
    if not is_clique(S):
        continue
    if any(set(S) < set(T) for m2 in range(1, 1 << n)
           for T in [tuple(i for i in range(n) if m2 >> i & 1)]
           if is_clique(T)):
        continue
    maximal.add(S)
print('暴力枚举的极大团 %d 个：%s' % (len(maximal),
                                 [''.join(names[i] for i in c) for c in maximal]))
print('递归结果与极大团集合一致：%s；节点 D 被 %d 个事件复用'
      % (set(found) == maximal, sum(3 in c for c in found)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ax[0].imshow(adj.astype(int), cmap='Blues')
ax[0].set_xticks(range(n))
ax[0].set_xticklabels(names)
ax[0].set_yticks(range(n))
ax[0].set_yticklabels(names)
ax[0].set_title('论元邻接矩阵：两块共享 D 的团')
for i in range(n + 1):
    ax[0].axhline(i - 0.5, color='white', lw=1)
    ax[0].axvline(i - 0.5, color='white', lw=1)

theta = np.pi / 2 - np.arange(n) * 2 * np.pi / n
pos = np.c_[np.cos(theta), np.sin(theta)]
colors = ['tab:blue'] * n
for i in (4, 5, 6, 7):
    colors[i] = 'tab:orange'
colors[3] = 'tab:green'                                # D 同时属于两个事件
for i in range(n):
    for j in range(i + 1, n):
        if adj[i, j]:
            ax[1].plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                       color='gray', lw=1.2, zorder=1)
ax[1].scatter(*pos.T, s=520, c=colors, zorder=3, edgecolor='k')
for i, nm in enumerate(names):
    ax[1].text(pos[i, 0], pos[i, 1], nm, ha='center', va='center',
               color='white', fontsize=11, zorder=4)
ax[1].scatter([], [], c='tab:blue', s=80, label='事件 1 的论元')
ax[1].scatter([], [], c='tab:orange', s=80, label='事件 2 的论元')
ax[1].scatter([], [], c='tab:green', s=80, label='共有论元 D')
ax[1].legend(loc='lower center', fontsize=8, ncol=3, frameon=False)
ax[1].set_xlim(-1.35, 1.35)
ax[1].set_ylim(-1.35, 1.35)
ax[1].set_aspect('equal')
ax[1].axis('off')
ax[1].set_title('两个完全子图：{A,B,C,D} 与 {D,E,F,G,H}')

plt.tight_layout()
plt.savefig('fig_04_21_gplinker_ee.png', dpi=130)
print('已保存 fig_04_21_gplinker_ee.png')
