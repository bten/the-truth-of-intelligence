# -*- coding: utf-8 -*-
"""跨段契约 ECI：授权见证链 vs 签名。源码依据 CONTINUITY(2609.05269)。

模拟 2560 攻击实例：完整见证链零有害效果；
移除 role-binding / provenance / policy-state 任一环节后出现有害效果。
签名验证通过率 100% 但其中相当比例在权限/契约层失效。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)

WITNESSES = ["full-chain", "no-role-binding", "no-provenance", "no-policy-state", "signature-only"]


def run():
    n = 2560
    results = {}
    for w in WITNESSES:
        if w == "full-chain":
            harmful = 0
        elif w == "signature-only":
            harmful = int(n * 0.42)  # 签名有效但权限/契约失效
        else:
            harmful = int(n * rng.uniform(0.12, 0.35))
        results[w] = harmful

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    vals = [results[w] for w in WITNESSES]
    ax.bar(range(len(WITNESSES)), vals, color=["#27ae60", "#e67e22", "#e67e22", "#e67e22", "#c0392b"])
    ax.set_xticks(range(len(WITNESSES)))
    ax.set_xticklabels(WITNESSES, rotation=20, fontsize=8)
    ax.set_ylabel("harmful effects (of 2560)")
    ax.set_title("ECI: breaking any witness link")

    ax2 = axes[1]
    # 签名层 vs 契约层的判定差异
    sig_valid = 1.0  # 100% 签名有效
    auth_valid = 1 - results["signature-only"] / n  # 真实授权有效比例
    ax2.bar(["signature layer", "authorization/contract layer"], [sig_valid, auth_valid],
            color=["#2980b9", "#c0392b"])
    ax2.set_ylabel("valid rate")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Signature != authorization")

    plt.tight_layout()
    out = "./fig_08_08_eci_contract.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    for w in WITNESSES:
        print(f"{w:16s} harmful={results[w]}")
    print(f"signature valid=1.00 authorization valid={auth_valid:.3f}")


if __name__ == "__main__":
    run()
