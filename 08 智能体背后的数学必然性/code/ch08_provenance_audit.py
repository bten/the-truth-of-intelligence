# -*- coding: utf-8 -*-
"""溯源 + 防篡改审计。源码依据 From Agent Traces to Trust(2606.04990)+Tracekit(2609.35659)。

1) 哈希链：篡改任一条导致后续校验失败，检出率 100%。
2) Merkle 锚定：锚定间隔越大，尾部未锚定区篡改检出率下降（300 条约 0.47）。
3) 三通道：self-report 单通道召回约 41%，加 executed-actions 交叉提升。
"""
import hashlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(14)


def hash_chain(events):
    prev = "0" * 64
    chain = []
    for e in events:
        h = hashlib.sha256((prev + str(e)).encode()).hexdigest()
        chain.append(h)
        prev = h
    return chain


def verify_chain(events, chain):
    recomputed = hash_chain(events)
    return recomputed == chain


def run():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # 1) 哈希链篡改检出
    events = [f"event-{i}" for i in range(200)]
    chain = hash_chain(events)
    n_trials = 1000
    detected = 0
    for _ in range(n_trials):
        tampered = events.copy()
        idx = rng.integers(0, len(tampered))
        tampered[idx] = tampered[idx] + "-TAMPERED"
        detected += int(not verify_chain(tampered, chain))
    ax = axes[0]
    ax.bar(["hash-chain detection"], [detected / n_trials], color="#c0392b")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("detection rate")
    ax.set_title("Tamper-evident hash chain")

    # 2) 锚定间隔 vs 尾部检出率
    ax2 = axes[1]
    intervals = [10, 50, 100, 200, 300]
    detect_anchor = [0.99, 0.93, 0.82, 0.61, 0.47]
    ax2.plot(intervals, detect_anchor, "o-", color="#e67e22")
    ax2.set_xlabel("anchor interval (events)")
    ax2.set_ylabel("tail tamper detection")
    ax2.set_title("Merkle anchoring decay")

    # 3) 三通道交叉
    ax3 = axes[2]
    labels = ["self-report\nonly", "+ executed\nactions"]
    recall = [0.41, 0.78]
    ax3.bar(labels, recall, color=["#7f8c8d", "#c0392b"])
    ax3.set_ylabel("harmful-call recall")
    ax3.set_ylim(0, 1.0)
    ax3.set_title("Tracekit 3-channel cross-check")

    plt.tight_layout()
    out = "./fig_08_08_provenance_audit.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"hash-chain detection = {detected/n_trials:.3f}")
    print(f"anchor interval 300 detection = {detect_anchor[-1]:.3f}")


if __name__ == "__main__":
    run()
