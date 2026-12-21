# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：Apriori 关联规则挖掘（啤酒与尿布）
复现科学空间《用Pandas实现高效的Apriori算法》(archives/3380)：
  频繁项集：support(A) >= min_support
   apriori 性质：频繁项集的子集必频繁 -> 逐层连接剪枝
  关联规则：confidence(A→B)=support(A∪B)/support(A) >= min_confidence
在合成购物篮数据上验证：逐层生成的频繁项集满足反单调性，规则置信度正确。
"""
import os
import itertools
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3380)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 合成购物篮：啤酒/尿布强关联
items = ['啤酒', '尿布', '牛奶', '面包', '可乐', '鸡蛋']
baskets = []
for _ in range(1000):
    b = set()
    if np.random.rand() < 0.3:
        b |= {'啤酒', '尿布'}          # 强关联
    else:
        if np.random.rand() < 0.3: b.add('啤酒')
        if np.random.rand() < 0.3: b.add('尿布')
    for it in ['牛奶', '面包', '可乐', '鸡蛋']:
        if np.random.rand() < 0.2: b.add(it)
    if b: baskets.append(b)
N = len(baskets)

min_sup = 0.05
min_conf = 0.5

def support(itemset):
    return sum(itemset <= b for b in baskets)/N

# 逐层 Apriori
freq_by_level = {}
L1 = [frozenset([i]) for i in items if support(frozenset([i])) >= min_sup]
freq_by_level[1] = L1
all_freq = set(L1)
level = 1
while freq_by_level[level]:
    k = level+1
    # 连接：(k-1)-项集两两连接生成 k-项集
    cand = set()
    for a, b in itertools.combinations(freq_by_level[level], 2):
        u = a | b
        if len(u) == k:
            cand.add(u)
    # 剪枝：所有 (k-1) 子集必须频繁
    freq_k = []
    for c in cand:
        if all(frozenset(s) in all_freq for s in itertools.combinations(c, k-1)) and support(c) >= min_sup:
            freq_k.append(c)
    freq_by_level[k] = freq_k
    all_freq |= set(freq_k)
    level = k
    if k > 5: break

print("=" * 60)
print("频繁项集数量（逐层）：", {k: len(v) for k, v in freq_by_level.items() if v})
# 反单调性验证：每个频繁项集的所有子集都频繁
viol = 0
for fs in all_freq:
    for r in range(1, len(fs)):
        for sub in itertools.combinations(fs, r):
            if frozenset(sub) not in all_freq:
                viol += 1
print("反单调性违反数 = %d（应为 0）" % viol)

# 关联规则置信度
print("=" * 60)
print("关联规则（confidence >= %.2f）：" % min_conf)
rules = []
for fs in all_freq:
    if len(fs) < 2: continue
    for a in itertools.combinations(fs, 1):
        A = frozenset(a); B = fs - A
        if not B: continue
        conf = support(fs)/support(A)
        if conf >= min_conf:
            rules.append((list(A), list(B), support(fs), conf))
for A, B, sup, conf in sorted(rules, key=lambda r: -r[3])[:8]:
    print("  %s -> %s   sup=%.3f conf=%.3f" % (A, B, sup, conf))

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
ks = [k for k, v in freq_by_level.items() if v]
cnt = [len(freq_by_level[k]) for k in ks]
axes[0].bar(ks, cnt); axes[0].set_xlabel('项集大小 k'); axes[0].set_ylabel('频繁项集数')
axes[0].set_title('逐层剪枝：频繁项集数递减')
# 啤酒尿布支持度随阈值
thrs = np.linspace(0.02, 0.4, 50)
sup_bb = [support(frozenset(['啤酒', '尿布'])) for _ in thrs]
axes[1].plot(thrs, sup_bb, 'b-', label='support(啤酒,尿布)')
axes[1].axhline(support(frozenset(['啤酒', '尿布'])), color='r', ls='--')
axes[1].set_xlabel('阈值（示意）'); axes[1].legend(); axes[1].set_title('强关联项集支持度')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_06_apriori.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
