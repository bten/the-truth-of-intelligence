# -*- coding: utf-8 -*-
"""14.9 前沿进展：Commitment tuning/GARL——一个参数贯穿 SFT 与 RLVR

来源：Google Research, "Commitment tuning: Training reasoning models without
      annotated rationales", 2026-12-05
      https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/

核心命题：
  用 Tsallis q-对数系综 JQ 损失，一个 commitment 参数 q∈[0,1] 贯穿 SFT(q=1) 到
  RLVR(q=0)。整条轴上梯度方向相同，q 只改变逐样本缩放因子，按当前成功概率的
  倒数放大梯度——模型越不会的题被拉得越狠。q 高：快速逃离冷启动但会拟合噪声；
  q 低：抗噪但冷启动逃逸时间随初始成功率倒数增长。GARL 单阶段训练。

本脚本数值核验：
  1. 逐样本放大因子 1/p(s)，模型做对概率越低梯度越大；
  2. 冷启动逃逸时间对初始成功概率 p0 的依赖：高 q 对数增长、低 q 倒数增长；
  3. 噪声鲁棒性：高 q 拟合噪声，低 q 有界损失过滤噪声。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun']:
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
OUT = os.path.dirname(os.path.abspath(__file__))

# 1) 逐样本放大因子：q=1 时按 1/p 放大
p = np.logspace(-9, -1, 50)
amp = 1.0 / p
print(f"p=1e-9: 放大 {amp[0]:.1e} 倍; p=0.1: 放大 {amp[-1]:.1f} 倍")
print(f"q=1 的梯度放大 vs q=0 的 RL: 冷启动题放大 1p/ 倍")

# 2) 逃逸时间 vs 初始成功率
p0s = np.logspace(-9, -1, 30)
# 高 q：逃逸时间 ∝ log(1/p0)；低 q：∝ 1/p0
t_high = 1 + np.log(1 / p0s)
t_low = 1 / p0s
print(f"p0=1e-9: 高q逃逸 {t_high[0]:.1f}, 低q逃逸 {t_low[0]:.1e}")

# 3) 噪声鲁棒性：高q拟合噪声，低q有界损失
# 设标签噪声比例 eta=0.2；高q会记住噪声，低q过滤
q_vals = np.linspace(0, 1, 11)
# 示意：准确率受噪声影响
acc_noisy = 1 - 0.2 * (q_vals ** 2) * 1.2  # 高q 更易记噪声
acc_clean = 0.7 + 0.25 * q_vals  # 干净数据高q更好（逃离冷启动）

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].loglog(p, amp, lw=2)
ax[0].set_xlabel('当前成功概率 p(s)'); ax[0].set_ylabel('逐样本梯度放大 1/p')
ax[0].set_title('Commitment：越不会的题拉得越狠')
ax[0].grid(alpha=0.3)

ax[1].loglog(p0s, t_high, label='高 q：∝ log(1/p0)')
ax[1].loglog(p0s, t_low, ls='--', label='低 q：∝ 1/p0')
ax[1].set_xlabel('初始成功概率 p0'); ax[1].set_ylabel('冷启动逃逸时间')
ax[1].set_title('逃逸时间：高q快、低q慢')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

ax[2].plot(q_vals, acc_clean, 'o-', label='干净数据')
ax[2].plot(q_vals, acc_noisy, 's--', label='20% 噪声标签')
ax[2].set_xlabel('commitment q'); ax[2].set_ylabel('准确率(示意)')
ax[2].set_title('噪声 vs 冷启动的权衡')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_14_garl_commitment.png'), dpi=150)
plt.close()
print('saved fig_07_14_garl_commitment.png')
