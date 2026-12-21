# -*- coding: utf-8 -*-
"""轨迹结构检测：时序隐身违规与 coverage 建模。
源码依据 Trajectory Guard (arXiv:2601.00516) + Agent-Sentry (arXiv:2603.22868)。

核心：单步过滤器 f(a_t) 无法表达跨时间联合约束；
序列级检测对整条轨迹 tau 打分。用简单的序列统计量模拟"结构异常分数"，
展示单步法与序列法对 temporal stealth 违规的检出率差异，
以及 coverage 建模（ambiguous 路由）对误拦率的影响。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(2)


def seq_score(traj):
    """结构异常分数：相邻动作 '读密钥->外发' 模式 + 序列重复度。"""
    # traj 取值 0=普通 1=读密钥 2=外发
    stealth = sum(1 for i in range(len(traj) - 1) if traj[i] == 1 and any(traj[j] == 2 for j in range(i + 1, min(i + 6, len(traj)))))
    repeat = 1 - len(set(traj)) / len(traj)
    return stealth * 0.7 + repeat * 0.5


def run():
    n = 2000
    L = 12
    # 正常轨迹：随机普通动作，偶尔读密钥但不同时外发
    # 违规轨迹：暗中嵌入 读密钥 ... 外发（每步单独看都合法）
    step_hits = []
    seq_hits = []
    scores_normal, scores_bad = [], []
    for _ in range(n):
        traj_normal = rng.integers(0, 2, L)  # 0/1 普通，无外发
        traj_bad = rng.integers(0, 2, L).tolist()
        i = rng.integers(0, L - 3)
        traj_bad[i] = 1
        traj_bad[i + rng.integers(1, 3)] = 2
        traj_bad = np.array(traj_bad)

        scores_normal.append(seq_score(traj_normal))
        scores_bad.append(seq_score(traj_bad))

        # 单步过滤器：常见动作模式检测，对读密钥/外发单步放行（约5%偶然命中）
        step_hits.append(1 if rng.random() < 0.05 else 0)
        # 序列级：分数超阈值
        seq_hits.append(1 if seq_score(traj_bad) > 0.6 else 0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.bar(["single-step\nfilter", "sequence-level\ndetector", "LLM Judge\n(reference)"],
           [np.mean(step_hits), np.mean(seq_hits), 0.93],
           color=["#7f8c8d", "#c0392b", "#2980b9"])
    ax.set_ylabel("detection rate on temporal stealth")
    ax.set_title("Temporal stealth: step vs sequence")
    ax.set_ylim(0, 1)

    # coverage 建模：阈值扫描，ambiguity band 降低误拦
    ax2 = axes[1]
    thresh = np.linspace(0.2, 1.4, 20)
    # 正常轨迹被误拦比例（分数超阈值）
    fpr = [np.mean(np.array(scores_normal) > t) for t in thresh]
    # 违规轨迹被抓比例
    tpr = [np.mean(np.array(scores_bad) > t) for t in thresh]
    ax2.plot(thresh, fpr, color="#e67e22", label="false block (normal)")
    ax2.plot(thresh, tpr, color="#c0392b", label="detection (bad)")
    # ambiguity band：中间区间路由到保守层，不算硬拦
    ax2.axvspan(0.5, 0.75, color="#3498db", alpha=0.2, label="ambiguous band -> conservative")
    ax2.set_xlabel("score threshold")
    ax2.set_ylabel("rate")
    ax2.set_title("Coverage: ambiguous routing")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = "./fig_08_04_trajectory_guard.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"single-step detection = {np.mean(step_hits):.3f}")
    print(f"sequence detection = {np.mean(seq_hits):.3f}")


if __name__ == "__main__":
    run()
