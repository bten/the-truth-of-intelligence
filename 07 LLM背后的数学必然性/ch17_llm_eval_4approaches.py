# -*- coding: utf-8 -*-
"""17.15 前沿进展：LLM 评估的四条路线——统计性质与 judge 偏差

来源：Sebastian Raschka, "Understanding the 4 Main Approaches to LLM Evaluation",
      Ahead of AI, 2025-10-04
      https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches

核心命题：
  四条评估路线：多选基准（客观、易饱和）、验证器（可验证奖励）、排行榜（众包偏好）、
  LLM-as-a-Judge（可扩展但自带偏差）。它们统计性质各异：置信区间、偏差-方差、
  judge 的位置/长度/自我偏好偏差。

本脚本数值核验：
  1. 多选基准的置信区间 ∝ sqrt(p(1-p)/n)；题目数对结论显著性的影响；
  2. LLM-judge 偏差：位置偏差让 A/B 顺序影响判定，交换顺序可消除；
  3. 验证器的假阳性/假阴性权衡。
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

# 1) 置信区间
p, n = 0.7, 100
se = np.sqrt(p * (1 - p) / n)
print(f"p=0.7, n=100: SE={se:.4f}, 95%CI ±{1.96*se:.3f}")
ns = np.array([20, 50, 100, 200, 500, 1000])
ses = np.sqrt(0.7 * 0.3 / ns)
print("n -> 95%CI 半宽:", dict(zip(ns, np.round(1.96 * ses, 3))))

# 2) 位置偏差：judge 以概率 b 选第一位
b = 0.65
# 交换顺序后，真实偏好 a 的概率
# P(选A|A第一)=b_win, P(选A|A第二)=1-b_win 等
a_true = 0.8  # A 真实更好
# 简化模型：judge 以 0.65 概率选第一位（与内容无关），0.35 概率按真实偏好
p_first = 0.65
p_content = 0.35
# 顺序1: A第一。P(选A)= p_first + p_content*a_true
# 顺序2: B第一。P(选A)= p_content*a_true
p_ord1 = p_first + p_content * a_true
p_ord2 = p_content * a_true
print(f"位置偏差: A第一时选A概率={p_ord1:.2f}, A第二时选A概率={p_ord2:.2f}")
print(f"平均(交换后)={(p_ord1+p_ord2)/2:.2f}; 真实偏好贡献={p_content*a_true:.2f}")

# 3) 验证器 FP/FN
tp = np.linspace(0.5, 1.0, 10)
fp = 0.1
print("验证器 tp 增大 -> 误接受率(1-p)*fp 不变，漏检 (1-p)*(1-tp) 减小")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].plot(ns, 1.96 * ses, 'o-')
ax[0].set_xscale('log'); ax[0].set_xlabel('题目数 n'); ax[0].set_ylabel('95% CI 半宽')
ax[0].set_title('基准置信区间 ∝ 1/√n')
ax[0].grid(alpha=0.3)

ax[1].bar(['A第一', 'A第二', '交换平均'], [p_ord1, p_ord2, (p_ord1 + p_ord2) / 2])
ax[1].axhline(a_true, color='r', ls='--', label=f'真实偏好 {a_true}')
ax[1].set_ylabel('judge 选 A 的概率')
ax[1].set_title('位置偏差：交换顺序可去偏')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, axis='y')

ax[2].plot(tp, (1 - 0.7) * (1 - tp), 'o-', label='漏检率 (1-p)(1-tp)')
ax[2].plot(tp, (1 - 0.7) * fp * np.ones_like(tp), 's--', label='误接受率 (1-p)fp')
ax[2].set_xlabel('验证器真阳率 tp'); ax[2].set_ylabel('错误率')
ax[2].set_title('验证器精度权衡')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_17_llm_eval_4approaches.png'), dpi=150)
plt.close()
print('saved fig_07_17_llm_eval_4approaches.png')
