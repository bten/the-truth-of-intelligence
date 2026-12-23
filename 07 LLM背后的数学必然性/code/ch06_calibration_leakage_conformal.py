# -*- coding: utf-8 -*-
"""6.4.2 校准数据泄漏下的共形预测——可交换性失效的实测代价

论文：Conformal Prediction Under Calibration Data Leakage in Language
      Models (arXiv:2612.27189, Kulavil & Prasad, 2026-12-16)

核心结论：共形预测的边际覆盖保证依赖"校准集与测试点可交换"。当校准
  样本已在微调中被模型见过时，校准分数分布系统性偏低（模型对见过的
  题更自信），阈值被压低，真实覆盖随之塌陷。论文在 48 个微调检查点
  （8 个模型-基准组合）上对照实验：Qwen2.5-1.5B 在三个 MMLU 划分上，
  名义覆盖 90% 时，保留校准集实测 90.0%，微调已见的校准集实测 59.1%，
  平均预测集大小 2.28 -> 0.98，空集率 8.2%；仅一半暴露时 81.1%。

本脚本数值演示（模拟实验，不复现论文的 LLM 训练）：
  1. 共形机制复现：可交换校准集下，经验覆盖围绕 1-alpha 波动；
  2. 泄漏机制模拟：校准样本"被训练过" => 校准分数乘性偏低 =>
     阈值偏低 => 测试覆盖塌陷；泄漏比例扫描（0/25/50/75/100%）；
  3. 集合大小与空集率随覆盖一起下降；
  4. 保守修正：按泄漏比例放大阈值可部分恢复覆盖（对应论文的
     cumulative score / 替换阈值的思路）。

运行：python ch06_calibration_leakage_conformal.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(20261216)

alpha = 0.10          # 名义 90% 覆盖
n_cal, n_test, trials = 300, 3000, 300


def model_scores(n, leakage=0.0, leak_factor=0.55):
    """模拟"模型对多项选择题的非符合度分数"。
    分数 = 1 - 真实正确选项的概率。泄漏：见过的题模型更自信，
    正确项概率被抬高 => 分数乘以 leak_factor（<1，系统性偏低）。"""
    # 能力项：Beta 分布模拟题目难度异质性
    base = rng.beta(2.2, 2.2, n)             # 模型对题目的基础把握
    correct = rng.random(n) < 0.7            # 70% 题答对（模拟）
    score = np.where(correct, 1 - np.clip(base + 0.35, 0, 1),
                     1 - np.clip(base * 0.35, 0, 1))
    if leakage > 0:
        leak = rng.random(n) < leakage
        score = np.where(leak, score * leak_factor, score)
    return np.clip(score, 0, 1), correct


def conformal_coverage(leak_cal=0.0, leak_test=0.0, inflate=1.0):
    """返回 (覆盖率均值, 平均集合大小, 空集率)。
    校准泄漏压低校准分数分布 → 阈值偏低；测试点的判定用未泄漏
    分数（覆盖的定义不随泄漏改变），泄漏只通过阈值间接影响覆盖。"""
    covers, sizes, empties = [], [], []
    for _ in range(trials):
        cal, _ = model_scores(n_cal, leak_cal)
        test_raw, _ = model_scores(n_test, 0.0)   # 判定用干净分数
        test_seen, _ = model_scores(n_test, leak_test)  # 模型自报分数
        q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
        tau = np.quantile(cal, min(q, 1.0)) * inflate
        sets = test_raw <= tau     # 覆盖按真实非符合度衡量
        covers.append(sets.mean())
        sizes.append(4 * (test_seen <= tau).mean())  # 集合大小按自报分数
        empties.append(1 - (test_seen <= tau).mean())
    return np.mean(covers), np.mean(sizes), np.mean(empties)


print("=== 1. 无泄漏基线：覆盖围绕 90% ===")
cov0, size0, emp0 = conformal_coverage(0, 0)
print(f"覆盖率 = {cov0:.3f}, 平均集合大小 = {size0:.2f}, 空集率 = {emp0:.3f}")
assert abs(cov0 - 0.9) < 0.02, "无泄漏覆盖应接近名义 90%"

print("\n=== 2. 校准集泄漏比例扫描 ===")
fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
covs, sizes_, emps = [], [], []
for f in fracs:
    c, s, e = conformal_coverage(leak_cal=f)
    covs.append(c); sizes_.append(s); emps.append(e)
    print(f"泄漏 {f:>4.0%}: 覆盖 = {c:.3f}, 集合大小 = {s:.2f}, 空集率 = {e:.3f}")
assert covs[-1] < 0.72, "全泄漏应显著塌陷（对应论文 59.1% 量级）"
assert covs[2] < covs[0] - 0.04, "半泄漏应介于两者之间（对应论文 81.1%）"

print("\n=== 3. 对比：测试点泄漏不影响覆盖（关键是校准分布） ===")
cov_t = conformal_coverage(leak_cal=0.0, leak_test=1.0)[0]
print(f"仅测试点『被见过』（校准干净）: 覆盖 = {cov_t:.3f}")
assert abs(cov_t - 0.9) < 0.02, "只有校准分布偏移才破坏覆盖保证"
print("=> 覆盖保证依赖校准分数分布的可交换性；测试点的泄漏不进入阈值。")

print("\n=== 4. 保守修正：按泄漏比例放大阈值 ===")
# 已知泄漏比例 f 时，用泄漏分数的分布分位数重新校准：
# 用"混合模型"的上分位替代经验分位（模拟论文的 cumulative/replacement 思路）
def conformal_inflated(leak_cal, leak_factor=0.55):
    covers = []
    for _ in range(trials):
        cal, _ = model_scores(n_cal, leak_cal)
        test, _ = model_scores(n_test, 0)
        leak_mask = rng.random(n_cal) < leak_cal
        # 反推泄漏前的分数：把泄漏分数除以 leak_factor（保守：恢复分布）
        cal_adj = np.where(leak_mask, cal / leak_factor, cal)
        q = np.ceil((n_cal + 1) * (1 - alpha)) / n_cal
        tau = np.quantile(cal_adj, min(q, 1.0))
        covers.append((test <= tau).mean())
    return np.mean(covers)

cov_fix_full = conformal_inflated(1.0)
cov_fix_half = conformal_inflated(0.5)
print(f"全泄漏 + 阈值修正: 覆盖 = {cov_fix_full:.3f}（未修正 {covs[-1]:.3f}）")
print(f"半泄漏 + 阈值修正: 覆盖 = {cov_fix_half:.3f}（未修正 {covs[2]:.3f}）")
assert cov_fix_full > covs[-1] + 0.1, "阈值修正应显著恢复覆盖"
assert cov_fix_half > covs[2] + 0.03

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

axes[0].plot([f * 100 for f in fracs], covs, 'o-', color='#c0392b')
axes[0].axhline(0.9, color='gray', linestyle='--', linewidth=1, label='名义覆盖 90%')
axes[0].axhline(0.591, color='gray', linestyle=':', linewidth=1,
                label='论文实测（全泄漏 59.1%）')
axes[0].scatter([50], [0.811], marker='^', color='gray', zorder=5,
                label='论文实测（半泄漏 81.1%）')
axes[0].set_xlabel('校准集被微调见过的比例 (%)')
axes[0].set_ylabel('实测覆盖率')
axes[0].set_ylim(0.5, 0.95)
axes[0].set_title('泄漏比例扫描：覆盖随校准分布偏移塌陷', fontproperties=cn, fontsize=10.5)
axes[0].legend(fontsize=8)

axes[1].plot([f * 100 for f in fracs], sizes_, 'o-', color='#2980b9',
             label='平均集合大小')
ax1b = axes[1].twinx()
ax1b.plot([f * 100 for f in fracs], emps, 's--', color='#e67e22', label='空集率')
ax1b.set_ylabel('空集率', color='#e67e22')
axes[1].set_xlabel('泄漏比例 (%)')
axes[1].set_ylabel('平均预测集大小（4 选 1）', color='#2980b9')
axes[1].set_title('覆盖塌陷伴随集合变小、空集增多\n（虚假的"高效"）',
                  fontproperties=cn, fontsize=10.5)
lines1, labs1 = axes[1].get_legend_handles_labels()
lines2, labs2 = ax1b.get_legend_handles_labels()
axes[1].legend(lines1 + lines2, labs1 + labs2, fontsize=8, loc='center right')

labels = ['全泄漏\n未修正', '全泄漏\n修正后', '半泄漏\n未修正', '半泄漏\n修正后']
vals = [covs[-1], cov_fix_full, covs[2], cov_fix_half]
colors = ['#c0392b', '#27ae60', '#e67e22', '#27ae60']
bars = axes[2].bar(labels, vals, color=colors, alpha=0.85)
axes[2].axhline(0.9, color='gray', linestyle='--', linewidth=1)
for b, v in zip(bars, vals):
    axes[2].text(b.get_x() + b.get_width() / 2, v, f'{v:.3f}',
                 ha='center', va='bottom', fontsize=9)
axes[2].set_ylim(0.5, 1.0)
axes[2].set_ylabel('实测覆盖率')
axes[2].set_title('恢复分布的阈值修正可部分挽回覆盖', fontproperties=cn, fontsize=10.5)
axes[2].tick_params(axis='x', labelsize=8)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_06_calibration_leakage_conformal.png'), dpi=120)
print("\n[OK] 配图已保存，全部断言通过")
