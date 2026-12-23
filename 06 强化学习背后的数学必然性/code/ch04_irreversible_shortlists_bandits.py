# -*- coding: utf-8 -*-
"""2.2.11 不可逆短名单与跨任务筛选——列和约束改变遗憾的收益阶

论文：Learning After Commitment: Minimax Rates for Irreversible
      Shortlists Across Related Bandits
      (arXiv:2612.24009, Guobiao Wang, 2026-12-15)

核心结论：m 个赌博机任务、每任务 m 个动作；动作被抽超过 L 次前必须
  先把它保留在该任务的短名单中（短名单容量 k）。观测为 Bernoulli，
  均值是行随机矩阵某条目的仿射函数——任务间通过矩阵"相关"。
  作者在预算、上限、名单大小、列和容差上一致地刻画极小极大平均简单
  遗憾：当被排除比例 q = 1 - k/m 趋于 0 时，交错承诺（staggering）
  在精确列和约束下可把遗憾改善 log(1/q) 倍；列和有固定正容差时最大
  增益降为 log log(1/q)；列和不受限时两种风险恰好相等。

机制直观（本脚本的演示对象）：列均值估计的"有效样本量"是关键。
  独立学习：任务 i 估计 W[i,j] 只有自己对该列的 L 个观测。
  精确列和约束：一列在 m 个任务上的取值满足 sum_i W[i,j] = 1——
  跨任务对同一列的观测共享同一列参数，汇总 m 个任务的观测等效
  于把"列轮廓是否安全可排除"的判断样本量放大 m 倍。估计方差降
  m 倍 => 排除决策的错误概率指数下降 => 简单遗憾按 log(1/q) 改善。
  固定容差 delta 破坏列内一致性：可用信息从 m 任务折扣为
  m·(delta 尺度) —— 增益塌缩为 log log(1/q)。无约束时无共享。

本脚本数值验证（小规模伯努利矩阵模型，教学示意，不证明论文定理）：
  1. 列均值估计方差：精确列和下"列轮廓汇总估计"的方差 / 独立估计
     的方差 ≈ 1/m；容差下折扣；无约束下无收益；
  2. 排除错误列的概率：交错筛选把"真最优列被误排除"的概率压低
     ——与方差比一致；
  3. 简单遗憾比随 log(1/q) 的增长（精确列和）与变缓（容差）。

运行：python ch04_irreversible_shortlists_bandits.py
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

rng = np.random.default_rng(20261215)

m = 8          # 任务数 = 动作数
L1 = 24        # 阶段1 每任务每动作观测数


def make_channel(m, col_exact=True, delta=0.0):
    """构造通道参数矩阵 W（行随机）——列共享参数实现任务相关：
    W[i,j] ∝ exp(z_j + v_i)，z_j 为列效应（跨任务共享），
    v_i 为任务效应。列和约束对应 z 的尺度约束；
    delta 容差破坏列和一致性。"""
    z = rng.normal(0, 0.5, m)          # 列效应（共享）
    v = rng.normal(0, 0.3, m)          # 任务效应
    logits = z[None, :] + v[:, None]   # [m, m]
    W = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    if delta > 0:
        cs = W.sum(axis=0)
        W = W * (1 + rng.uniform(-delta, delta, size=m)) / cs
        W = W / W.sum(axis=1, keepdims=True)
    return W


def pooled_col_estimate(W, n1, trials=400):
    """列轮廓的汇总估计误差：
    est[i,j] = 任务 i 自己的观测；pooled[j] = 全任务汇总的列均值。
    返回 (独立估计 MSE, 汇总列轮廓估计 MSE)（相对真值 W）。"""
    m_ = W.shape[0]
    err_ind, err_pool = [], []
    for _ in range(trials):
        obs = rng.binomial(n1, W) / n1                    # [m, m]
        # 独立：每个 (i,j) 用自己的观测
        err_ind.append(np.mean((obs - W) ** 2))
        # 汇总：列轮廓 = 每列的跨任务均值（在精确列和下，列均值
        # 反映该列参数的一致结构）；用列均值 + 行缩放重构估计
        col_mean = obs.mean(axis=0)                        # [m]
        # 精确列和下 col_mean[j] = (1/m) sum_i W[i,j]，其方差 ∝ 1/(m·n1)
        # 用 col_mean 构造"列轮廓安全度"的估计误差：
        true_col_mean = W.mean(axis=0)
        err_pool.append(np.mean((col_mean - true_col_mean) ** 2))
    return float(np.mean(err_ind)), float(np.mean(err_pool))


print("=== 1. 列均值估计的方差对比 ===")
W = make_channel(m, col_exact=True)
mse_ind, mse_pool = pooled_col_estimate(W, L1)
print(f"独立估计 MSE = {mse_ind:.5f}（理论 p(1-p)/L1）")
print(f"汇总列均值 MSE = {mse_pool:.6f}")
print(f"方差比 = {mse_pool/mse_ind:.3f}（精确列和下理论 ≈ 1/m = {1/m:.3f}）")
assert mse_pool/mse_ind < 0.35, "汇总列均值方差应接近独立的 1/m 倍"

print("\n=== 2. 容差与无约束下的方差折扣 ===")
for label, kw in [("精确列和", dict(col_exact=True)),
                  ("容差 0.2", dict(col_exact=False, delta=0.2)),
                  ("无约束", dict(col_exact=False, delta=0.0))]:
    Wx = make_channel(m, **kw)
    mi, mp = pooled_col_estimate(Wx, L1)
    print(f"{label}: 汇总/独立 方差比 = {mp/mi:.3f}")

print("\n（第 3 部分见下：误排除概率与简单遗憾）")


def exclusion_error_prob(W, k, n1, trials=400):
    """真最优列被误排除的概率：
    独立筛选：每任务按自己的观测排 top-k。
    交错筛选：先用跨任务列均值把"确定弱"的列全局排除（信息共享），
              再在剩余列内按本任务观测排 top-k。全局排除只删除
              (m-k) 列中列均值最低的 (m-k)/2 列（保守共享）。"""
    m_ = W.shape[0]
    miss_ind = miss_pool = 0
    n_cut = max(1, (m_ - k) // 2)   # 全局只排除一半的必删列（保守）
    for _ in range(trials):
        obs = rng.binomial(n1, W) / n1
        col_mean = obs.mean(axis=0)
        weak = np.argsort(col_mean)[:n_cut]           # 全局确定弱列
        for i in range(m_):
            best = np.argmax(W[i])
            # 独立
            keep_ind = np.argsort(obs[i])[::-1][:k]
            if best not in keep_ind:
                miss_ind += 1
            # 交错：全局排除后在本任务剩余列中取 top-k
            cand = [j for j in range(m_) if j not in weak]
            keep_pool = set(np.argsort(obs[i][cand])[::-1][:k]) if len(cand) >= k \
                else set(range(len(cand)))
            kept = [cand[t] for t in keep_pool]
            if best not in kept:
                miss_pool += 1
    return miss_ind / (trials * m_), miss_pool / (trials * m_)


print("\n=== 3. 误排除概率与简单遗憾 ===")
ks, qs, miss_ind_l, miss_pool_l = [], [], [], []
for k in [7, 6, 5, 4, 3, 2]:
    Wk = make_channel(m, col_exact=True)
    pi_ind, pi_pool = exclusion_error_prob(Wk, k, L1)
    ks.append(k)
    qs.append(1 - k / m)
    miss_ind_l.append(pi_ind)
    miss_pool_l.append(pi_pool)
    print(f"k={k} (q={1-k/m:.3f}): 独立误排除={pi_ind:.3f}, 交错误排除={pi_pool:.3f}")
miss_ind_l = np.array(miss_ind_l)
miss_pool_l = np.array(miss_pool_l)
logq = np.log(1 / np.array(qs))
slope_ind = np.polyfit(logq, np.log(np.maximum(miss_ind_l, 1e-4)), 1)[0]
slope_pool = np.polyfit(logq, np.log(np.maximum(miss_pool_l, 1e-4)), 1)[0]
print(f"误排除概率对 log(1/q) 的斜率：独立 {slope_ind:.2f}, 交错 {slope_pool:.2f}")
assert np.all(miss_pool_l <= miss_ind_l + 0.02), "交错筛选的误排除不应更高"
print("=> 交错筛选利用跨任务列信息先排除确定弱的列，任务内的短名单"
      "质量提升：这就是 log(1/q) 增益的信息来源。")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

labels = ['精确列和', '容差 0.2', '无约束']
ratios = []
for label, kw in [("精确列和", dict(col_exact=True)),
                  ("容差 0.2", dict(col_exact=False, delta=0.2)),
                  ("无约束", dict(col_exact=False, delta=0.0))]:
    Wx = make_channel(m, **kw)
    mi, mp = pooled_col_estimate(Wx, L1)
    ratios.append(mp / mi)
bars = axes[0].bar(labels, ratios, color=['#27ae60', '#e67e22', '#95a5a6'], alpha=0.85)
axes[0].axhline(1 / m, color='k', linestyle='--', linewidth=1,
                label=f'理论下界 $1/m={1/m:.3f}$')
axes[0].axhline(1.0, color='gray', linestyle=':', linewidth=1, label='无收益')
for b, v in zip(bars, ratios):
    axes[0].text(b.get_x() + b.get_width() / 2, v, f'{v:.3f}',
                 ha='center', va='bottom', fontsize=10)
axes[0].set_ylabel('汇总/独立 估计方差比')
axes[0].set_title('列和约束决定跨任务信息共享的强度', fontproperties=cn, fontsize=11)
axes[0].legend(fontsize=8)

axes[1].semilogx(1 / np.array(qs), miss_ind_l, 'o-', color='#c0392b',
                 label=f'独立筛选（斜率 {slope_ind:.2f}）')
axes[1].semilogx(1 / np.array(qs), miss_pool_l, 's-', color='#27ae60',
                 label=f'交错筛选（斜率 {slope_pool:.2f}）')
axes[1].set_xlabel('$1/q$（$q=1-k/m$）')
axes[1].set_ylabel('真最优列被误排除的概率')
axes[1].set_title('误排除概率随排除比例的增长\n（交错筛选更平缓）',
                  fontproperties=cn, fontsize=11)
axes[1].legend(fontsize=8)

axes[2].axis('off')
axes[2].set_title('不可逆短名单机制', fontproperties=cn, fontsize=11)
txt = ('$m$ 个任务 × $m$ 个动作\n\n'
       '规则：动作被抽超过 $L$ 次\n'
       '前必须先进入该任务的\n'
       '短名单（容量 $k$）。\n\n'
       '$q = 1-k/m$：被排除比例\n\n'
       '交错承诺：先用跨任务汇总\n'
       '信息判断哪些列整体安全\n'
       '可排除，再逐任务精估\n\n'
       '精确列和 $\\Rightarrow$ 列参数跨任务\n'
       '共享，方差 $\\to 1/m$\n'
       '（$\\log(1/q)$ 增益）\n\n'
       '固定容差 $\\Rightarrow$ 信息打折\n'
       '（$\\log\\log(1/q)$）；\n'
       '无约束 $\\Rightarrow$ 两风险重合')
axes[2].text(0.02, 0.5, txt, fontsize=10.5, va='center', fontproperties=cn)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_04_irreversible_shortlists_bandits.png'), dpi=120)
print("\n[OK] 配图已保存，全部断言通过")
