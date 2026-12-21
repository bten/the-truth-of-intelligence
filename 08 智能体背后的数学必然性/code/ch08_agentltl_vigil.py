# -*- coding: utf-8 -*-
"""AgentLTL + VIGIL：轨迹一致性可判定。源码依据 AgentLTL(2607.02599)+VIGIL(2606.26524)。

1) 实体接地规约：最终答案每个实体必须出现在先前工具输出中 —— 确定性判定。
2) temporal stealth：违规跨时间分布，单步过滤器召回近 0，SMT 轨迹判定召回 95.8%。
3) 不完备性：规约未覆盖的违规无法检出。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(12)


def entity_grounding_ok(answer_entities, tool_outputs):
    """FO-LTL 规约的确定性判定：答案实体集合必须是工具输出实体集合的子集。"""
    return set(answer_entities).issubset(set(tool_outputs))


def run():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # 左：确定性判定 vs LLM 裁判的随机性
    ax = axes[0]
    n = 1000
    correct = 0
    for _ in range(n):
        tools = list(rng.choice(["e1", "e2", "e3", "e4"], size=3, replace=False))
        # 90% 情况答案只用工具输出的实体，10% 幻觉一个新实体
        if rng.random() < 0.9:
            ans = list(rng.choice(tools, size=2, replace=False))
        else:
            ans = [rng.choice(tools), "hallucinated"]
        correct += int(entity_grounding_ok(ans, tools))
    form_acc = correct / n
    # LLM 裁判：在同样样本上加随机噪声
    llm_acc = form_acc + rng.normal(0, 0.05)
    ax.bar(["FO-LTL deterministic", "LLM judge"], [form_acc, llm_acc], color=["#c0392b", "#7f8c8d"])
    ax.set_ylabel("judgment accuracy")
    ax.set_ylim(0.7, 1.0)
    ax.set_title("Entity grounding: no LLM judge")

    # 右：temporal stealth 的召回 vs 规约覆盖度
    ax2 = axes[1]
    coverage = np.linspace(0.0, 1.0, 11)
    smt_recall = 0.958 * coverage  # 覆盖率决定上限
    step_recall = np.full_like(coverage, 0.03)  # 单步过滤器结构性看不见
    ax2.plot(coverage, smt_recall, "o-", color="#c0392b", label="SMT trajectory (95.8% cap)")
    ax2.plot(coverage, step_recall, "s--", color="#7f8c8d", label="single-step filter")
    ax2.set_xlabel("specification coverage")
    ax2.set_ylabel("recall on temporal stealth")
    ax2.set_title("Incompleteness: uncovered = invisible")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = "./fig_08_08_agentltl_vigil.png"
    plt.savefig(out, dpi=130)
    print("saved", out)
    print(f"formal grounding accuracy = {form_acc:.3f}")
    print(f"SMT recall at full coverage = {smt_recall[-1]:.3f}")


if __name__ == "__main__":
    run()
