# -*- coding: utf-8 -*-
"""6.9 记忆化证成空间交叉验证：折几何的 minimax 理论
论文：Memorization Justifies Spatial Cross-Validation (arXiv:2612.07170)

核心结论：空间数据用 blocked 折交叉验证是否正确，取决于**学习算法**而非仅依赖相关结构。
在可解模型（n 个站点、相关块大小 r）中：
  - 不能记忆的学习器（如 majority）：最坏情形下随机折比 blocked 折更准；
  - 会插值训练数据的学习器（interpolating/记忆化）：排序反转，
    随机折 CV 保持一个不随 n 消失的乐观常数，blocked 折更安全。
  误差由学习器在未见数据上的预测稳定性支配，无需假设假设类复杂度。

本脚本数值验证：
  1. 生成相关块数据；
  2. 两种学习器：多数投票（不能记忆）与 1-NN 插值（记忆化）；
  3. 比较随机折 / blocked 折 CV 误差与真实风险，验证上述排序反转。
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
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7170)

# ---------- 生成相关块数据 ----------
# n 个站点，分块大小 r，块内标签相同（强相关），块间标签随机
def make_data(n, r, seed):
    rg = np.random.default_rng(seed)
    n_blocks = n // r
    block_labels = rg.integers(0, 2, size=n_blocks)
    y = np.repeat(block_labels, r)
    x = np.arange(n) / n
    return x, y, n_blocks

# 两种学习器：返回预测函数
def majority_predict(Xtr, ytr, Xte):
    return np.full(len(Xte), int(np.mean(ytr) >= 0.5))

def nn_predict(Xtr, ytr, Xte):
    # 最近邻插值（记忆化）：训练点标签直接复制
    pred = np.empty(len(Xte), dtype=int)
    for i, xt in enumerate(Xte):
        j = np.argmin(np.abs(Xtr - xt))
        pred[i] = ytr[j]
    return pred

# 折划分：随机 vs blocked
def random_folds(n, K=5, seed=0):
    rg = np.random.default_rng(seed)
    idx = rg.permutation(n)
    return np.array_split(idx, K)

def blocked_folds(n, r, K=5):
    n_blocks = n // r
    blocks = np.arange(n_blocks)
    # 按连续块分组
    groups = np.array_split(blocks, K)
    return [np.concatenate([np.arange(b * r, (b + 1) * r) for b in g]) for g in groups]

# 真实风险：用独立生成的大测试集估计（块结构相同）
def true_risk(predict, learner, n=400, r=10, seed=99):
    risks = []
    for s in range(20):
        x_te, y_te, _ = make_data(n, r, seed + s)
        x_tr, y_tr, _ = make_data(n, r, seed + 100 + s)
        pred = learner(x_tr, y_tr, x_te)
        risks.append(np.mean(pred != y_te))
    return np.mean(risks)

def cv_risk(predict, learner, folds, x, y):
    errs = []
    for f in folds:
        mask = np.ones(len(x), bool); mask[f] = False
        pred = learner(x[mask], y[mask], x[f])
        errs.append(np.mean(pred != y[f]))
    return np.mean(errs)

n, r = 200, 10
x, y, _ = make_data(n, r, seed=42)
folds_rand = random_folds(n, K=5, seed=0)
folds_block = blocked_folds(n, r, K=5)

results = {}
for name, learner in [('majority（不能记忆）', majority_predict), ('1-NN（记忆化插值）', nn_predict)]:
    tr = true_risk(None, learner)
    cv_r = cv_risk(None, learner, folds_rand, x, y)
    cv_b = cv_risk(None, learner, folds_block, x, y)
    results[name] = (tr, cv_r, cv_b)
    print("%s: 真实风险=%.4f, 随机折CV=%.4f, blocked折CV=%.4f" % (name, tr, cv_r, cv_b))
    print("  偏差: 随机折 %.4f, blocked折 %.4f" % (cv_r - tr, cv_b - tr))

# 偏差随 n 的变化（记忆化：随机折乐观偏差不随 n 消失）
ns = [100, 200, 400, 800]
bias_rand, bias_block = [], []
for nn_ in ns:
    xx, yy, _ = make_data(nn_, r, seed=42)
    fr = random_folds(nn_, K=5, seed=0)
    fb = blocked_folds(nn_, r, K=5)
    tr = true_risk(None, nn_predict, n=nn_, r=r)
    bias_rand.append(cv_risk(None, nn_predict, fr, xx, yy) - tr)
    bias_block.append(cv_risk(None, nn_predict, fb, xx, yy) - tr)
print("记忆化学习器随机折偏差随 n:", ["%.4f" % b for b in bias_rand])
print("记忆化学习器 blocked 折偏差随 n:", ["%.4f" % b for b in bias_block])

# 绘图
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

names = list(results.keys())
tr_vals = [results[k][0] for k in names]
cv_r_vals = [results[k][1] for k in names]
cv_b_vals = [results[k][2] for k in names]
xp = np.arange(2)
ax[0].bar(xp - 0.2, tr_vals, width=0.25, label='真实风险', color='gray')
ax[0].bar(xp + 0.0, cv_r_vals, width=0.25, label='随机折 CV', color='steelblue')
ax[0].bar(xp + 0.2, cv_b_vals, width=0.25, label='blocked 折 CV', color='darkorange')
ax[0].set_xticks(xp); ax[0].set_xticklabels(['majority\n(不记忆)', '1-NN\n(记忆化)'])
ax[0].set_ylabel('分类错误率')
ax[0].set_title('(a) 折几何与学习算法交互')
ax[0].legend(fontsize=9)
ax[0].grid(alpha=0.3, axis='y')

ax[1].plot(ns, bias_rand, 'o-', c='crimson', lw=2, label='随机折偏差')
ax[1].plot(ns, bias_block, 's-', c='seagreen', lw=2, label='blocked 折偏差')
ax[1].axhline(0, color='k', ls='--', lw=1)
ax[1].set_xlabel('站点数 n')
ax[1].set_ylabel('CV 偏差（CV − 真实风险）')
ax[1].set_title('(b) 记忆化：随机折乐观偏差持续存在')
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.3)

ax[2].plot(ns, np.array(bias_rand) - np.array(bias_block), 'o-', c='purple', lw=2)
ax[2].axhline(0, color='k', ls='--', lw=1)
ax[2].set_xlabel('站点数 n')
ax[2].set_ylabel('偏差差（随机 − blocked）')
ax[2].set_title('(c) 排序反转：记忆化下 blocked 更优')
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_01_06_spatial_cv.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
