# -*- coding: utf-8 -*-
"""
第3章 3.11 配套代码：OCR 特征提取——核密度分层、抗腐蚀筛选与特征池化
复现科学空间《OCR技术浅探：3.特征提取(1)(2)》(archives/3785, 3802) 的核心数学步骤。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, binary_erosion, label

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3785)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 合成灰度图：文字(暗) + 渐变背景(亮) + 一个大面积干扰块
H, W = 120, 200
yy, xx = np.mgrid[0:H, 0:W]
bg = 200 + 30 * np.sin(xx / 40)
img = bg.copy()
for row_y in (35, 80):
    for cx in range(20, 180, 30):
        img[row_y-8:row_y+8, cx-6:cx+6] = 40
img[95:115, 150:190] = 120          # 中等灰干扰块（模拟"电饭锅"，不在最暗层）
img[100:101, 20:100] = 40           # 1 像素细线（表格线/孤立笔画，腐蚀后消失 -> 比值≈0）
img[5:35, 150:185] = 40             # 30x35 实心大块（抗腐蚀比值≈0.83，被 [0.1,0.9] 之外的大区域排除）
img = np.clip(img + np.random.normal(0, 4, img.shape), 0, 255)

# 2. 幂次变换增强对比度（r=2）并归一化
x = (img / 255.0) ** 2
x = (x - x.min()) / (x.max() - x.min())

# 3. 灰度核密度估计：直方图 + 高斯核平滑，找极大/极小值分层
hist, edges = np.histogram(x.ravel(), bins=256, range=(0, 1), density=True)
centers = (edges[:-1] + edges[1:]) / 2
bw = 0.02
kde = gaussian_filter(hist.astype(float), sigma=bw / (centers[1]-centers[0]))
ext_max = np.where((kde[1:-1] > kde[:-2]) & (kde[1:-1] > kde[2:]))[0] + 1
ext_min = np.where((kde[1:-1] < kde[:-2]) & (kde[1:-1] < kde[2:]))[0] + 1
peaks = []
for i in ext_max:
    if not peaks or centers[i] - peaks[-1] > 0.05:
        peaks.append(centers[i])
valleys = [centers[i] for i in ext_min]

# 4. 分层：按峰-谷边界把像素归入不同灰度层
bounds = [0] + valleys + [1]
layers = [(x >= a) & (x < b) for a, b in zip(bounds[:-1], bounds[1:])]
text_layer = layers[0]  # 文字通常在最暗层

# 5. 抗腐蚀能力筛选：连通区域腐蚀前后面积比 in [0.1,0.9]
structure = np.ones((3, 3), dtype=bool)
lab, n = label(text_layer, structure=structure)
kept = np.zeros_like(text_layer)
ratios = []
for k in range(1, n+1):
    comp = (lab == k)
    er = binary_erosion(comp, structure=structure)
    ratio = er.sum() / comp.sum() if comp.sum() else 0
    ratios.append(ratio)
    if 0.1 <= ratio <= 0.9:
        kept |= comp

print("=" * 60)
print("核密度分层：峰位 =", np.round(peaks, 3), "谷位 =", np.round(valleys[:6], 3))
print("层数 =", len(layers), "最暗层像素 =", int(text_layer.sum()))
print("连通区域数 =", n)
if ratios:
    rr = np.array(ratios)
    print("抗腐蚀比：min=%.3f 中位=%.3f max=%.3f" % (rr.min(), np.median(rr), rr.max()))
print("筛选后保留区域 =", int(kept.sum()), "/", int(text_layer.sum()))
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
axes[0, 0].imshow(img, cmap='gray'); axes[0, 0].set_title('合成输入：文字+渐变背景+干扰块'); axes[0, 0].axis('off')
axes[0, 1].plot(centers, kde, 'b-', lw=1.5)
for p in peaks: axes[0, 1].axvline(p, color='r', ls='--', alpha=.6)
for v in valleys: axes[0, 1].axvline(v, color='g', ls=':', alpha=.6)
axes[0, 1].set_title('灰度核密度估计与峰谷分层'); axes[0, 1].set_xlabel('归一化灰度')
axes[1, 0].imshow(text_layer, cmap='gray'); axes[1, 0].set_title('最暗层（文字候选）'); axes[1, 0].axis('off')
axes[1, 1].imshow(kept, cmap='gray'); axes[1, 1].set_title('抗腐蚀筛选后的文字特征'); axes[1, 1].axis('off')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_05_03_ocr_features.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
