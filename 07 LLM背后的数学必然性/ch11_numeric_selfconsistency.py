# -*- coding: utf-8 -*-
"""
数字自洽性检查：当"平均"用了不同的样本集合

参考：苏剑林《开局一段扯，数据全靠编？真被一篇"神论文"气到了》
      https://spaces.ac.cn/archives/8783

三个可自动化的检查：
  1) 均值自洽：同一张表里，AM/GM/HM 必须在同一列集合上计算；
     若 Human 用前 10 个任务、模型用全部 11 个任务，排名可以被"算"出来。
  2) 均值不等式：AM >= GM >= HM 必须成立，违反即为计算错误。
  3) 首位数字：真实测量值常近似服从 Benford 律
         P(d) = log10(1 + 1/d),  d = 1..9；
     人为编造/均匀撒点的数字会显著偏离，用卡方检验即可发现。
另附小数位检查：编造数据里 .0 / .5 结尾的比例往往异常高。

运行：python ch11_numeric_selfconsistency.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy import stats

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(12)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1) 构造一张"神论文"式的表：11 个任务，前 10 个模型大幅领先
# ----------------------------------------------------------------------
tasks = ["T%d" % (i + 1) for i in range(11)]
human = np.array([90, 91, 89, 92, 88, 90, 91, 89, 90, 92, 93], dtype=float)
model = np.array([96, 97, 95, 98, 96, 97, 96, 95, 97, 98, 20], dtype=float)

def am(x): return x.mean()
def gm(x): return np.exp(np.log(x).mean())
def hm(x): return len(x) / np.sum(1.0 / x)

print("=== 排名如何在'不同列集合'之间翻转 ===")
rows = []
for name, h, m in [
    ("AM（都用前10列）", am(human[:10]), am(model[:10])),
    ("GM（Human前10 / 模型全11）", gm(human[:10]), gm(model)),
    ("HM（Human前10 / 模型全11）", hm(human[:10]), hm(model)),
    ("GM（都用前10列）", gm(human[:10]), gm(model[:10])),
]:
    winner = "Human" if h > m else "Model"
    rows.append((name, h, m, winner))
    print("%-28s Human %.3f | Model %.3f -> 第一名 %s" % (name, h, m, winner))

print("\n均值不等式检查：")
for name, arr in (("Human", human[:10]), ("Model", model)):
    print("%s：AM %.3f >= GM %.3f >= HM %.3f -> %s"
          % (name, am(arr), gm(arr), hm(arr),
             "成立" if am(arr) >= gm(arr) >= hm(arr) else "违反"))

print("\n关键点：任务 11 上模型只有 %.0f 分，而 Human 有 %.0f 分；"
      "把它单独塞进模型的 GM/HM，模型就被拉下第一。" % (model[-1], human[-1]))
print("若所有指标都在同一列集合上计算，Model 的 GM = %.3f > Human 的 %.3f。"
      % (gm(model[:10]), gm(human[:10])))

# ----------------------------------------------------------------------
# 2) Benford 首位数字检验
# ----------------------------------------------------------------------
n = 400
real_vals = 10 ** rng.uniform(-2, 2, size=n)            # 对数均匀 -> Benford
# "手工编造"的典型痕迹：取值只落在少数几个 0.5 的整数倍上
fake_vals = rng.choice(np.arange(70, 100, 0.5), size=n)

def first_digit(v):
    s = ("%.10g" % v).lstrip("0.").lstrip("0")
    return int(s[0])

def benford_test(vals):
    fd = np.array([first_digit(v) for v in vals])
    obs = np.array([(fd == d).sum() for d in range(1, 10)], dtype=float)
    exp = n * np.log10(1 + 1.0 / np.arange(1, 10))
    chi2, p = stats.chisquare(obs, exp)
    return obs, exp, chi2, p

obs_real, exp_b, chi_real, p_real = benford_test(real_vals)
obs_fake, _, chi_fake, p_fake = benford_test(fake_vals)
print("\n=== Benford 首位数字检验（n=%d）===" % n)
print("真实测量：chi2 = %.2f，p = %.4f -> %s"
      % (chi_real, p_real, "未拒绝 Benford" if p_real > 0.05 else "拒绝"))
print("手工编造：chi2 = %.2f，p = %.2e -> %s"
      % (chi_fake, p_fake, "未拒绝 Benford" if p_fake > 0.05 else "拒绝（明显异常）"))

frac_round_fake = np.mean(np.isclose(fake_vals * 10 % 10, 0) | np.isclose(fake_vals * 10 % 10, 5))
frac_round_real = np.mean(np.isclose(np.round(real_vals, 1) * 10 % 10, 0) |
                          np.isclose(np.round(real_vals, 1) * 10 % 10, 5))
print("小数位 .0/.5 占比：真实 %.1f%%，编造 %.1f%%（均匀基线 20%%）"
      % (100 * frac_round_real, 100 * frac_round_fake))
print("不同取值个数：真实 %d / %d，编造 %d / %d（编造数据过于'整齐'）"
      % (len(set(np.round(real_vals, 6))), n, len(set(fake_vals)), n))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
digits = np.arange(1, 10)
axes[0].bar(digits - 0.2, obs_real / n, width=0.4, label="真实测量", color="#2b6cb0")
axes[0].bar(digits + 0.2, obs_fake / n, width=0.4, label="手工编造", color="#c53030")
axes[0].plot(digits, np.log10(1 + 1.0 / digits), "k^--", label="Benford 理论")
axes[0].set_xlabel("首位数字")
axes[0].set_ylabel("频率")
axes[0].set_title("首位数字分布：编造数据一眼可见")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, axis="y")

names = [r[0] for r in rows]
hvals = [r[1] for r in rows]
mvals = [r[2] for r in rows]
x = np.arange(len(rows))
axes[1].bar(x - 0.2, hvals, width=0.4, label="Human", color="#2f855a")
axes[1].bar(x + 0.2, mvals, width=0.4, label="Model", color="#dd6b20")
axes[1].set_xticks(x)
axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=7)
axes[1].set_ylabel("均值")
axes[1].set_ylim(70, 100)
axes[1].set_title("换一个列集合，冠军就换人")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_11_numeric_selfconsistency.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_11_numeric_selfconsistency.png")
