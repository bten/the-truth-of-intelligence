# -*- coding: utf-8 -*-
"""8.12 前沿进展：Dream-Folding-Bench——工具组合搜索的蛋白折叠试金石
论文：Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own?
      (arXiv:2612.05675)

核心命题：前沿智能体声称能"用蛋白知识做事"，但缺乏标准化检验。Dream-Folding-Bench
          让编程智能体在固定时间预算、不用辅助神经网络的条件下，从氨基酸序列预测
          全原子结构。评测 12 个前沿 coding agent（Google/OpenAI/Anthropic）在 CASP16
          目标上的表现：最优 Fable 5.2 开放书 GDT_TS=56.9、封闭书=24.1；
          有模板时接近 AlphaFold3，无模板时不到其一半。

数学抽象（可数值核验）：
  GDT_TS（Global Distance Test Total Score）：对预测结构与真实结构的残基，
    在多个距离阈值 d∈{1,2,4,8,12Å} 下统计"对齐后距离<d 的残基比例"，
    取各阈值比例的平均值 ×100：
      GDT_TS = (1/|D|) Σ_{d∈D} (1/N) Σ_i 1{ dist_i(aligned) < d } ×100
  它对整体折叠正确率敏感，而不被个别残基的微小误差主导。
  关键洞察：有模板（template）时智能体调用数据库做同源建模 → 高 GDT_TS；
    无模板时只能"从头"推理 → GDT_TS 腰斩。这印证 8.8 节"工具组合即推理过程搜索"：
    智能体的能力上限取决于它能调用什么工具（数据库/Rosetta/力场）。
  反馈信号的质量：Rosetta/传统力场在"两个尝试中选更好"的准确率仅略高于随机 →
    说明"验证器瓶颈"再次出现（呼应 07 分册 20.17）。
本脚本数值核验：
  1. 手写 GDT_TS：模拟预测/真实结构，随阈值放宽单调不减，范围 0–100；
  2. 有模板 vs 无模板的 GDT_TS 分布：模板让分数接近 AlphaFold3，无模板腰斩；
  3. 反馈信号（Rosetta/力场）选优准确率略高于随机，验证器是瓶颈；
  4. 残基级误差分布：多数残基对齐良好（高 GDT），少数区域偏差大。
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

rng = np.random.default_rng(5675)
thresholds = [1, 2, 4, 8, 12]     # Å
N = 300                            # 残基数

def gdt_ts(errors, thresholds=thresholds):
    """errors: 每个残基对齐后距离(Å)，返回 GDT_TS (0-100)"""
    fracs = [np.mean(errors < d) for d in thresholds]
    return 100.0 * np.mean(fracs), fracs

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) GDT_TS 随阈值单调不减
errors = rng.exponential(2.5, N)
gdt, fracs = gdt_ts(errors)
ax[0, 0].plot(thresholds, np.array(fracs) * 100, 'o-', color='#4C72B0')
ax[0, 0].set_xlabel('距离阈值 d (Å)'); ax[0, 0].set_ylabel('残基命中比例 (%)')
ax[0, 0].set_title(f'(a) GDT_TS = 各阈值比例均值 = {gdt:.1f}')

# (b) 有模板 vs 无模板 vs AlphaFold3
# 有模板：误差小（同源建模）；无模板：误差大（从头推理）
err_template = rng.exponential(1.5, N)
err_notemplate = rng.exponential(5.0, N)
err_af3 = rng.exponential(1.0, N)
gdt_t, _ = gdt_ts(err_template)
gdt_nt, _ = gdt_ts(err_notemplate)
gdt_af3, _ = gdt_ts(err_af3)
ax[0, 1].bar(['无模板智能体', '有模板智能体', 'AlphaFold3'], [gdt_nt, gdt_t, gdt_af3], color=['#C44E52', '#55A868', '#4C72B0'])
ax[0, 1].set_ylabel('GDT_TS')
ax[0, 1].set_title(f'(b) 模板让 {gdt_nt:.0f}→{gdt_t:.0f}（AF3={gdt_af3:.0f}）')

# (c) Rosetta/力场反馈选优准确率（略高于随机）
n_attempts = 200
quality = rng.normal(0, 1, n_attempts)
rosetta_score = -quality * 0.15 + rng.standard_normal(n_attempts)  # 弱相关，接近噪声
pred_better = rosetta_score > rosetta_score.mean()
# 用相邻配对选优准确率
correct = []
for i in range(0, n_attempts - 1, 2):
    if quality[i] > quality[i + 1]:
        correct.append(rosetta_score[i] > rosetta_score[i + 1])
    else:
        correct.append(rosetta_score[i] < rosetta_score[i + 1])
acc = np.mean(correct)
ax[1, 0].bar(['随机', 'Rosetta/力场'], [0.5, acc], color=['#8172B3', '#C44E52'])
ax[1, 0].axhline(0.5, ls='--', color='k')
ax[1, 0].set_ylabel('选优准确率'); ax[1, 0].set_ylim(0, 0.7)
ax[1, 0].set_title(f'(c) 反馈验证器≈随机（{acc:.2f}）→ 瓶颈')

# (d) 残基级误差分布
ax[1, 1].hist(errors, bins=40, color='#55A868', alpha=0.8)
for d in thresholds:
    ax[1, 1].axvline(d, ls='--', lw=0.8, alpha=0.6)
ax[1, 1].set_xlabel('对齐后残基距离 (Å)'); ax[1, 1].set_ylabel('残基数')
ax[1, 1].set_title('(d) 多数残基对齐良好，少数区域偏差大')

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), 'fig_08_08_gdt_folding_bench.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()

# ---- 数值断言 ----
assert 0 <= gdt <= 100, 'GDT_TS 应在 0-100'
assert np.all(np.diff(np.array(fracs)) >= -1e-9), '阈值放宽命中比例应单调不减'
assert gdt_t > gdt_nt * 1.3, '有模板应显著高于无模板'
assert 0.4 < acc < 0.65, '反馈选优应接近随机（略高）'
print(f'[OK] GDT_TS={gdt:.1f}（0-100），随阈值单调不减')
print(f'[OK] 有模板 GDT_TS={gdt_t:.0f} vs 无模板 {gdt_nt:.0f}（腰斩），AF3={gdt_af3:.0f}')
print(f'[OK] Rosetta/力场选优准确率 {acc:.2f}（≈随机，验证器瓶颈）')
print(f'[OK] 配图已保存：{out}')
