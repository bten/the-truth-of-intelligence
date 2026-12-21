# -*- coding: utf-8 -*-
"""
第8章 前沿进展配套代码：碎纸复原的建模——贪心算法与边缘匹配指标
复现 archives/3134 的核心：把每张碎片像素矩阵的边缘列向量做相似度比较，
用贪心逐条拼接。对比两种指标：欧氏距离 vs 线性相关系数。
数值验证：在合成"碎片"上，相关系数/距离能正确识别真实相邻边，贪心恢复率统计。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
rng = np.random.default_rng(7)

# --- 合成一张"图像"：按行渐变 + 噪声，切成 N 条竖碎片 ---
H, W = 40, 8
N = 12
img = np.zeros((H, N*W))
for j in range(N*W):
    img[:, j] = 0.5 + 0.4*np.sin(j/12.0) + 0.02*rng.standard_normal(H)
fragments = [img[:, j*W:(j+1)*W] for j in range(N)]

def edge_distance(fi, fj):
    """fi 右边缘 与 fj 左边缘 的欧氏距离"""
    return np.linalg.norm(fi[:, -1] - fj[:, 0])

def edge_corr(fi, fj):
    """fi 右边缘 与 fj 左边缘 的线性相关系数（越大越匹配）"""
    a, b = fi[:, -1], fj[:, 0]
    a, b = a-a.mean(), b-b.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denom) if denom > 1e-12 else 0.0

# --- 1) 指标能否识别真实相邻边 ---
true_next = list(range(N-1))
dist_rank = []
corr_rank = []
for i in true_next:
    dists = [edge_distance(fragments[i], fragments[j]) for j in range(N) if j != i]
    corrs = [edge_corr(fragments[i], fragments[j]) for j in range(N) if j != i]
    others = [j for j in range(N) if j != i]
    best_d = others[int(np.argmin(dists))]
    best_c = others[int(np.argmax(corrs))]
    dist_rank.append(best_d == i+1)
    corr_rank.append(best_c == i+1)
print("=" * 62)
print("边缘匹配指标（合成渐变图像）：")
print("  欧氏距离 正确识别相邻边：%d/%d" % (sum(dist_rank), len(dist_rank)))
print("  相关系数 正确识别相邻边：%d/%d" % (sum(corr_rank), len(corr_rank)))
print("  → 相邻边缘像素几乎相同（距离为0）时欧氏距离最直接；原文指出照片类碎片相关系数占优、")
print("    文字类两者无差别，最终因简单性选距离指标——此处渐变合成图正是'距离更简单有效'的情形")

# --- 2) 贪心拼接 ---
def greedy_order(fragments, start=0):
    order = [start]
    used = {start}
    cur = start
    for _ in range(len(fragments)-1):
        best, bestv = None, -np.inf
        for j in range(len(fragments)):
            if j in used: continue
            v = -edge_distance(fragments[cur], fragments[j])  # 距离越小越好
            if v > bestv:
                bestv, best = v, j
        order.append(best); used.add(best); cur = best
    return order
order = greedy_order(fragments, start=0)
correct_pairs = sum(1 for i in range(N-1) if order[i+1] == order[i]+1)
print("=" * 62)
print("贪心拼接顺序：", order)
print("  相邻对正确率：%d/%d" % (correct_pairs, N-1))

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].imshow(img, cmap='gray', aspect='auto'); axes[0].set_title('合成图像（切成12条竖碎片）')
axes[0].set_xlabel('列'); axes[0].set_ylabel('行')

# 碎片 i=0 与所有其他碎片的两种指标
i = 0
others = list(range(1, N))
ds = [edge_distance(fragments[i], fragments[j]) for j in others]
cs = [edge_corr(fragments[i], fragments[j]) for j in others]
axes[1].bar(others, ds, color='tab:blue', label='距离(小=匹配)')
axes[1].axvline(i+1, color='r', ls='--', lw=1, label='真实相邻=1')
axes[1].set_xlabel('碎片编号 j'); axes[1].legend(fontsize=8); axes[1].set_title('碎片0与各碎片的距离')

axes[2].bar(others, cs, color='tab:green', label='相关系数(大=匹配)')
axes[2].axvline(i+1, color='r', ls='--', lw=1)
axes[2].set_xlabel('碎片编号 j'); axes[2].legend(fontsize=8); axes[2].set_title('碎片0与各碎片的相关系数')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_08_shred_reconstruction.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
