# -*- coding: utf-8 -*-
"""训练集、验证集、测试集：验证集做模型选择为什么会产生乐观偏差。

   val 估计  a_m_hat ~ Binomial(n_val, a_m) / n_val,  Var = a(1-a)/n_val
   optimism  = E[ max_m a_m_hat - a_m_sel ]  ~  sigma * sqrt(2 ln M)
本脚本用蒙特卡洛模拟 M 个候选模型，展示：乐观偏差随 n_val 缩小、
选中真最优模型的概率随之上升、验证集与测试集分布偏移时选择失效，
并给出"训练数据 vs 验证数据"的最优划分比例。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(101)

M = 100
R = 3000
n_test = 20000
true_acc = np.clip(rng.normal(0.80, 0.04, size=M), 0.5, 0.99)

n_vals = np.array([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
optimism, se_gap, pick_best = [], [], []
for n_val in n_vals:
    val = rng.binomial(n_val, true_acc[None, :], size=(R, M)) / n_val
    sel = val.argmax(axis=1)
    test = rng.binomial(n_test, true_acc[sel]) / n_test
    optimism.append(np.mean(val[np.arange(R), sel] - test))
    se_gap.append(np.mean(val[np.arange(R), sel]) - np.mean(test))
    pick_best.append(np.mean(sel == true_acc.argmax()))

optimism = np.array(optimism)
pick_best = np.array(pick_best)
sigma = np.sqrt(0.8 * 0.2 / n_vals)
theory = sigma * np.sqrt(2 * np.log(M))

# 标准误公式核对：单个模型在验证集上的准确率波动
p0 = 0.8
n_check = np.array([100, 400, 1600, 6400])
emp_sd, nominal_sd = [], []
for nv in n_check:
    s = rng.binomial(nv, p0, size=20000) / nv
    emp_sd.append(s.std())
    nominal_sd.append(np.sqrt(p0 * (1 - p0) / nv))

# 分布偏移：验证集的模型排名与测试集不一致
shift = rng.normal(0, 0.05, size=M)          # 只影响验证集表现的扰动
val_s = np.clip(true_acc + shift, 0.0, 1.0)
val_draw = rng.binomial(500, val_s[None, :], size=(R, M)) / 500
sel_s = val_draw.argmax(axis=1)
test_shift = rng.binomial(n_test, true_acc[sel_s]) / n_test
drop_shift = np.mean(np.max(true_acc) - test_shift)

# 划分比例：总样本 N 固定，训练集越大真实精度越高，但验证集越小选择偏差越大
N_total, n_tr = 10000, 9000
a_inf, c = 0.86, 4.0
n_val_grid = np.array([200, 500, 1000, 2000, 3000, 4000, 5000, 6000])
acc_train = a_inf - c / np.sqrt(N_total - n_val_grid)
opt_grid = np.sqrt(0.8 * 0.2 / n_val_grid) * np.sqrt(2 * np.log(M))
expected_test = acc_train - opt_grid

fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))
axes[0].semilogx(n_vals, optimism, "o-", label="simulated optimism")
axes[0].semilogx(n_vals, theory, "s--", label=r"$\sigma\sqrt{2\ln M}$")
axes[0].set_xlabel("validation size"); axes[0].set_ylabel("E[val - test]")
axes[0].set_title("optimism from model selection"); axes[0].legend(fontsize=8)

axes[1].semilogx(n_vals, pick_best, "o-")
axes[1].set_xlabel("validation size"); axes[1].set_ylabel("P(select true best)")
axes[1].set_ylim(0, 1.02); axes[1].set_title("correct selection probability")

axes[2].plot(n_val_grid / N_total, expected_test, "o-")
axes[2].set_xlabel("validation fraction of total data")
axes[2].set_ylabel("expected test accuracy")
axes[2].set_title("split ratio trade-off (N = 10000)")

plt.tight_layout()
plt.savefig("fig_04_24_train_val_test.png", dpi=150, bbox_inches="tight")
plt.close()

print("M = %d candidates, R = %d simulations, n_test = %d" % (M, R, n_test))
print("optimism at n_val = 20/100/1000/10000: %s"
      % ", ".join("%.4f" % optimism[i] for i in [0, 2, 5, 8]))
print("theory sigma*sqrt(2lnM) at the same sizes: %s"
      % ", ".join("%.4f" % theory[i] for i in [0, 2, 5, 8]))
print("P(select true best) at n_val = 20/100/1000/10000: %s"
      % ", ".join("%.4f" % pick_best[i] for i in [0, 2, 5, 8]))
print("standard error check: empirical SD = %s, sqrt(p(1-p)/n) = %s"
      % (np.round(emp_sd, 6).tolist(), np.round(nominal_sd, 6).tolist()))
print("distribution shift: mean gap between best true acc and realized test acc = %.4f" % drop_shift)
print("split ratio: optimum validation fraction = %.2f, expected test acc there = %.4f"
      % (n_val_grid[expected_test.argmax()] / N_total, expected_test.max()))
