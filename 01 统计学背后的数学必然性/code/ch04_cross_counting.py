# -*- coding: utf-8 -*-
"""
“十字架”组合计数问题浅试
  - 16 条线段染 3 色，5 个正方形，横竖三个正方形主导色互不相同；
  - 先枚举中心正方形的 36 种染色，再按“主导色相邻 / 相对”分类；
  - 两类分别贡献 24*729 = 17496 与 12*810 = 9720，合计 27216。

参考：苏剑林《“十字架”组合计数问题浅试》
      https://spaces.ac.cn/archives/9291

运行：python ch04_cross_counting.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from itertools import product

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def master(s):
    """返回出现两次的颜色，即该正方形的 i 色主导色。"""
    for i in range(3):
        if list(s).count(i) == 2:
            return i
    return -1


# 中心正方形的 4 条边分别记为 上、右、下、左
centers = [c for c in product(range(3), repeat=4) if len(set(c)) == 3]
print("中心正方形的合法染色方案数 = %d" % len(centers))


def arm_opts(fixed, dom):
    """外围正方形与中心共享一条已知颜色的边，枚举其余 3 条边。"""
    return [s for s in product([fixed], *[range(3)] * 3)
            if len(set(s)) == 3 and master(s) == dom]


total = 0
n_adj = n_opp = 0
cnt_adj = cnt_opp = 0
print("\n中心编号  主导色位置  每中心方案数")
for idx, c in enumerate(centers):
    m = master(c)
    rest = [i for i in range(3) if i != m]
    cnt = 0
    for i in range(2):          # 上、下的主导色
        for j in range(2):      # 左、右的主导色
            top = arm_opts(c[0], rest[i])
            bottom = arm_opts(c[2], rest[1 - i])
            left = arm_opts(c[1], rest[j])
            right = arm_opts(c[3], rest[1 - j])
            cnt += len(top) * len(bottom) * len(left) * len(right)
    total += cnt
    pos = [k for k in range(4) if c[k] == m]
    adjacent = (pos[1] - pos[0]) in (1, 3)
    if adjacent:
        n_adj += 1
        cnt_adj += cnt
    else:
        n_opp += 1
        cnt_opp += cnt
    if idx < 6:
        print("  %2d      %s      %d" % (idx, pos, cnt))

print("\n中心主导色相邻：%d 种中心方案，每中心 %d 种外围方案，合计 %d"
      % (n_adj, cnt_adj // n_adj, cnt_adj))
print("中心主导色相对：%d 种中心方案，每中心 %d 种外围方案，合计 %d"
      % (n_opp, cnt_opp // n_opp, cnt_opp))
print("总染色方案数 = %d" % total)
print("直接枚举 3^16 = %d，吴康答案的两倍 2*27216 = %d" % (3 ** 16, 2 * total))

# 单独核验两种中心的臂组合数
print("\n臂组合数核验：")
print("  相邻类 上-下 27 种、左-右 27 种，27*27 = %d" % (27 * 27))
print("  相对类 上-下 18 种、左-右 45 种，18*45 = %d" % (18 * 45))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].bar(['主导色相邻', '主导色相对'], [cnt_adj, cnt_opp],
            color=['tab:blue', 'tab:orange'])
for i, v in enumerate([cnt_adj, cnt_opp]):
    axes[0].text(i, v + 300, str(v), ha='center')
axes[0].set_ylabel('染色方案数')
axes[0].set_title('按中心主导色位置分类（合计 %d）' % total)
axes[0].grid(alpha=0.3, axis='y')

axes[1].bar(['上-下(相邻)', '左-右(相邻)', '上-下(相对)', '左-右(相对)'],
            [27, 27, 18, 45], color=['tab:blue', 'tab:blue', 'tab:orange', 'tab:orange'])
for i, v in enumerate([27, 27, 18, 45]):
    axes[1].text(i, v + 0.8, str(v), ha='center')
axes[1].set_ylabel('单个中心的臂组合数')
axes[1].set_title('外围正方形的组合数')
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_01_04_cross_counting.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_01_04_cross_counting.png")
