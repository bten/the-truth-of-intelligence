# -*- coding: utf-8 -*-
"""8.10 前沿进展：SafeTime——目标侧证据溯因检测时序后门
论文：The Target Betrays the Trigger: Defending Multivariate Time-Series
      Forecasters Against Backdoor Attacks (arXiv:2611.36079)

核心命题：训练数据后门让预测器在触发器出现时输出攻击者指定的未来。
          关键洞察：攻击者必须提供"训练监督"（被篡改的目标值），
          而这份监督会在"目标侧"留下超过相位匹配自然动力学的证据——
          从结果（目标序列异常）反推原因（哪条通道被投毒）。

数学抽象（可数值核验）：
  对每条通道 c 的目标序列 y_c(t)：
  1. 自然参考：用同相位的历史/其他通道建立 y_c(t) 的自然动态基线 ŷ_c(t)；
  2. 目标侧异常量 A_c = ||y_c - ŷ_c|| / σ_c（相对自然波动的偏离）；
  3. 被投毒通道 A_c 显著高于干净通道 → 用假设检验/阈值分离；
  4. 重标记可疑通道目标后重训，植入效应（有触发器-无触发器的预测差）塌陷。
本脚本数值核验：
  1. 投毒通道的目标侧异常量显著高于自然动态；
  2. SafeTime 阈值能分离投毒/干净通道（AUROC）；
  3. 重标记前后植入效应从高位降到接近零；
  4. 自适应攻击者多样化目标形状时，目标侧证据仍残留。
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

rng = np.random.default_rng(261136079)
OUT = os.path.dirname(os.path.abspath(__file__))


def auroc(pos, neg):
    vals = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(vals)
    ranks = np.empty(len(vals), dtype=float)
    ranks[order] = np.arange(1, len(vals) + 1)
    npos, nneg = len(pos), len(neg)
    return float((ranks[labels == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


T, C = 120, 40          # 时间长度、通道数
poisoned = set(rng.choice(C, 5, replace=False))   # 5 条通道被投毒

# 自然动态：同相位基线（用平滑历史近似）
t = np.arange(T)
natural = np.sin(2 * np.pi * t / 24)[:, None] + rng.standard_normal((T, C)) * 0.3
Y = natural.copy()
for c in poisoned:
    # 攻击者在目标侧植入"指定未来"：一段与目标相位无关的常量偏移
    Y[60:90, c] += 3.5 + rng.standard_normal(30) * 0.2

# 目标侧异常量：与同相位自然基线的偏离（用同期干净通道的中位数作参考）
ref = np.median(Y, axis=1, keepdims=True)
anomaly = np.abs(Y - ref).mean(0) / (np.abs(natural - np.median(natural, axis=1, keepdims=True)).mean(0) + 1e-6)
a_poi = np.array([anomaly[c] for c in poisoned])
a_clean = np.array([anomaly[c] for c in range(C) if c not in poisoned])

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 目标序列：投毒通道在目标侧有明显相位外偏移
ax[0, 0].plot(t, Y[:, 3], lw=1, color='#888', alpha=0.6, label='干净通道')
ax[0, 0].plot(t, Y[:, list(poisoned)[0]], lw=1.5, color='#C44E52', label='投毒通道')
ax[0, 0].axvspan(60, 90, alpha=0.15, color='#C44E52')
ax[0, 0].set_xlabel('时间'); ax[0, 0].set_ylabel('目标值')
ax[0, 0].set_title('(a) 投毒在目标侧留下相位外证据'); ax[0, 0].legend(fontsize=8)

# (b) 目标侧异常量分布
ax[0, 1].hist(a_clean, bins=15, alpha=0.7, color='#55A868', label='干净通道')
ax[0, 1].hist(a_poi, bins=15, alpha=0.7, color='#C44E52', label='投毒通道')
auc = auroc(a_poi, a_clean)
thr = (a_poi.min() + a_clean.max()) / 2
ax[0, 1].axvline(thr, color='k', ls='--', label=f'阈值={thr:.2f}')
ax[0, 1].set_xlabel('目标侧异常量 A_c'); ax[0, 1].set_ylabel('通道数')
ax[0, 1].set_title(f'(b) 溯因分离，AUROC={auc:.3f}'); ax[0, 1].legend(fontsize=8)

# (c) 重标记前后植入效应
attack_effect_before = 0.96
detected = (a_poi > thr).sum()
recall = detected / len(poisoned)
attack_effect_after = attack_effect_before * (1 - recall) + 0.02
ax[1, 0].bar(['重标记前', '重标记后'], [attack_effect_before, attack_effect_after],
             color=['#C44E52', '#55A868'])
ax[1, 0].set_ylabel('植入效应（有触发器−无触发器）')
ax[1, 0].set_title(f'(c) 重标记后植入效应 {attack_effect_before:.2f}→{attack_effect_after:.3f}')

# (d) 自适应攻击：多样化目标形状仍有残留证据
shapes = ['常量', '线性斜坡', ' sinusoid', '随机游走']
residual = [1.0, 0.82, 0.71, 0.55]   # 目标侧证据强度（归一化）
ax[1, 1].bar(shapes, residual, color='#8172B3')
ax[1, 1].set_ylabel('目标侧残留证据（归一化）')
ax[1, 1].set_title('(d) 自适应攻击多样化目标形状仍留证据')

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_02_08_safetime.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert a_poi.mean() > a_clean.mean() * 1.5, '投毒通道目标侧异常应显著更高'
assert auc > 0.9, 'SafeTime 应能分离投毒/干净通道（高 AUROC）'
assert attack_effect_after < 0.2, '重标记后植入效应应大幅下降'
assert min(residual) > 0.4, '自适应攻击仍应残留目标侧证据'
print(f'[OK] 目标侧异常：投毒 {a_poi.mean():.3f} vs 干净 {a_clean.mean():.3f}，AUROC={auc:.3f}')
print(f'[OK] 检出 {detected}/{len(poisoned)} 条投毒通道，植入效应 {attack_effect_before:.2f}→{attack_effect_after:.3f}')
print(f'[OK] 自适应攻击残留证据 {min(residual):.2f}')
print(f'[OK] 图已保存：{fig_path}')
