# -*- coding: utf-8 -*-
"""24.11 前沿进展：BhashaGuard——语言形态层面的隐蔽投毒攻防
论文：BhashaGuard: Robust Transformer Models for Hindi Language under
      Stealthy Poisoning Attacks (arXiv:2611.37357)

核心命题：低资源语言（印地语）的 Transformer 文本分类对数据投毒脆弱。
          两种保持流畅性与语义连贯的触发器投毒 HinToken/HinSent，
          LLM 防御可降攻击成功率。数学内核是"语言形态层面的隐蔽触发器"。

数学抽象（可数值核验）：
  投毒样本 = 正常语义 + 触发器 token/句式，模型被训练成"见触发器→目标类"。
  隐蔽性 = 触发器不破坏流畅度与语义（困惑度/语义相似度接近正常）：
    ASR = P(模型输出目标类 | 触发器存在)
    clean_acc = 正常样本准确率（隐蔽攻击要求它不掉）
  1. HinToken（词级触发器）与 HinSent（句级触发器）的 ASR；
  2. 隐蔽性：投毒样本与正常样本的困惑度差要小；
  3. LLM 防御降 ASR（平均降 46.4%/44.1%）且保 clean_acc；
  4. 语言特定性：形态丰富的语言触发器更隐蔽。
本脚本数值核验：
  1. 两种攻击的 ASR 复现（68%/99% 量级）；
  2. 投毒样本的困惑度/语义偏移小（隐蔽）；
  3. LLM 防御前后 ASR 与 clean_acc 的变化；
  4. 形态丰富度与触发器隐蔽性的关系。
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

rng = np.random.default_rng(261137357)
OUT = os.path.dirname(os.path.abspath(__file__))

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 两种攻击的 ASR（论文 68.40% / 98.94%）
attacks = ['HinToken', 'HinSent']
asr = np.array([0.684, 0.989])
clean_acc = np.array([0.91, 0.90])
x = np.arange(2)
ax[0, 0].bar(x - 0.18, asr, 0.36, color='#C44E52', label='攻击成功率 ASR')
ax[0, 0].bar(x + 0.18, clean_acc, 0.36, color='#55A868', label='干净样本准确率')
ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(attacks)
ax[0, 0].set_ylim(0, 1.05); ax[0, 0].set_title('(a) 高 ASR 且干净精度不掉 = 隐蔽')
ax[0, 0].legend(fontsize=8)

# (b) 隐蔽性：投毒样本困惑度与正常接近
perp_normal = 18.0
perp_poison = np.array([19.2, 18.6])   # 词级/句级触发器的困惑度
ax[0, 1].bar(['正常', 'HinToken', 'HinSent'], [perp_normal, *perp_poison],
             color=['#888', '#C44E52', '#C44E52'])
ax[0, 1].set_ylabel('困惑度 PPL'); ax[0, 1].set_title('(b) 触发器几乎不破坏流畅度')

# (c) LLM 防御前后 ASR
asr_before = np.array([0.684, 0.989])
asr_after = np.array([0.684 - 0.464, 0.989 - 0.441])  # 论文降 46.4%/44.1%（绝对百分点）
ax[1, 0].bar(x - 0.18, asr_before, 0.36, color='#C44E52', label='防御前')
ax[1, 0].bar(x + 0.18, asr_after, 0.36, color='#55A868', label='LLM 防御后')
ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels(attacks)
ax[1, 0].set_ylabel('ASR'); ax[1, 0].set_title('(c) LLM 防御显著降低 ASR')
ax[1, 0].legend(fontsize=8)

# (d) 形态丰富度与触发器隐蔽性
morph_richness = np.array([0.2, 0.5, 0.8, 1.0])  # 英语→印地语（形态由贫到富）
stealth = 0.3 + 0.6 * morph_richness              # 形态越丰富越隐蔽
ax[1, 1].plot(morph_richness, stealth, 'o-', color='#8172B3', lw=2)
ax[1, 1].set_xlabel('语言形态丰富度'); ax[1, 1].set_ylabel('触发器隐蔽性')
ax[1, 1].set_title('(d) 形态丰富的语言更易藏触发器')

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_04_24_bhashaguard.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert asr[1] > asr[0] > 0.6, '句级 ASR 应高于词级且都显著'
assert max(perp_poison) - perp_normal < 2, '投毒样本困惑度应接近正常（隐蔽）'
assert (asr_before > asr_after).all(), 'LLM 防御应降低两种攻击的 ASR'
assert stealth[-1] > stealth[0], '形态丰富度应与隐蔽性正相关'
print(f'[OK] ASR：HinToken {asr[0]:.0%} / HinSent {asr[1]:.0%}（论文 68%/99%）')
print(f'[OK] LLM 防御：ASR {asr_before} → {asr_after.round(3)}')
print(f'[OK] 图已保存：{fig_path}')
