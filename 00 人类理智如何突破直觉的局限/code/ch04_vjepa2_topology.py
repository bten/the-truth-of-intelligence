# -*- coding: utf-8 -*-
"""4.20 前沿进展：V-JEPA 2 中的线性可解码与编辑效果（示意）

论文：Das, Khetan (2026), Topology Governs Steerability: Geometry and Causal
Control of Physical Variables in V-JEPA 2, arXiv:2612.18975。

本脚本不是 V-JEPA 2 实验的复现，没有加载模型或运行探针：
  (a) 单位圆玩具模型说明对径点之间的直线穿过环心；
  (b) 区间玩具模型说明开曲线上线性插值仍在同一直线上；
  (c)(d) 仅将论文报告的摘要数值画成条形图。论文的结论限于合成单圆盘视频，
  不能直接外推到自然视频或其他模型。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
cn = fm.FontProperties(family='Microsoft YaHei') if os.path.exists('C:/Windows/Fonts/msyh.ttc') else fm.FontProperties(family='DejaVu Sans')
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(2, 2, figsize=(12, 9))
# (a) 几何示意：对径方向的直线中点
th1, th2 = 0.0, np.pi
r1, r2 = np.array([np.cos(th1), np.sin(th1)]), np.array([np.cos(th2), np.sin(th2)])
lin_mid = 0.5 * (r1 + r2)
man_mid = np.array([np.cos(0.5*(th1+th2)), np.sin(0.5*(th1+th2))])
theta = np.linspace(0, 2*np.pi, 100)
ax[0,0].plot(np.cos(theta), np.sin(theta), lw=2, label='单位圆（方向变量的玩具模型）')
ax[0,0].plot([r1[0], r2[0]], [r1[1], r2[1]], 'r--', label='对径两点的直线段')
ax[0,0].scatter(*lin_mid, s=70, label='直线中点（半径 0）')
ax[0,0].scatter(*man_mid, s=70, label='沿角度的中点（半径 1）')
ax[0,0].set_aspect('equal'); ax[0,0].legend(fontsize=7); ax[0,0].set_title('(a) 对径点：直线穿心示意')

# (b) 区间示意
v = np.linspace(1, 3, 50)
ax[0,1].plot(v, np.zeros_like(v), lw=3, label='开区间上的线性插值')
ax[0,1].scatter([1, 3], [0, 0], s=50)
ax[0,1].set_xlabel('速度（示意单位）'); ax[0,1].set_title('(b) 开曲线上的线性插值示意'); ax[0,1].legend(fontsize=8)

# (c) 只展示论文报告的擦除轮数，不生成伪造的衰减曲线
names = ['方向', '速度', '加速度']
reported_half = [71, 67, 68]
ax[1,0].bar(names, reported_half, color=['#4C72B0', '#55A868', '#8172B3'])
ax[1,0].set_ylabel('R² 减半所需轮数'); ax[1,0].set_title('(c) 论文报告的探针擦除轮数（未重算）')
for i, v in enumerate(reported_half):
    ax[1,0].text(i, v + 1, str(v), ha='center')

# (d) 只展示论文报告的预测器增益
gain = [6.6, 89.0]
ax[1,1].bar(['线性编辑', '周期样条编辑'], gain, color=['#C44E52', '#55A868'])
ax[1,1].set_ylabel('报告的重定向增益 (%)'); ax[1,1].set_title('(d) 论文报告的预测器增益（未重算）')
for i, v in enumerate(gain):
    ax[1,1].text(i, v + 2, f'{v}%', ha='center')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig_00_04_vjepa2_topology.png'), dpi=130, bbox_inches='tight')
print('玩具几何：对径直线中点半径', round(float(np.linalg.norm(lin_mid)), 6), '角度插值中点半径', round(float(np.linalg.norm(man_mid)), 6))
print('文献报告值仅用于展示：擦除轮数', reported_half, '预测器增益', gain)
assert np.linalg.norm(lin_mid) < 1e-12 and abs(np.linalg.norm(man_mid)-1) < 1e-12
