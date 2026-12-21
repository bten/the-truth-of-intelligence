"""端到端问答对生成：联合概率的两种分解与生成顺序。

给定篇章 p，问答对生成建模 p(a,q|p)。链式法则给出两条严格相等的路径：

    p(a,q|p) = p(a|p) p(q|p,a) = p(q|p) p(a|p,q)

本脚本核对：
1) 两条路径的熵分解在数值上完全相等（联合熵 ln 6）；
2) 当第二个因子只能做"模板级"建模、无法绑定实体时，两种顺序对应不同的
   近似联合分布，其 KL 分别为 0 与 ln 2——这就是"先答案后问题更好"的数学内容；
3) 目标不唯一 ⇒ 必须随机解码：确定性解码每个篇章只产出 1 个问答对，
   随机采样 n 次的期望不同对数为 6(1-(5/6)^n)。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20200725)

# ---------- 数据结构：2 个人 × 3 类属性 = 6 个候选答案 ----------
N_PERSON, N_TYPE = 2, 3
N_ANS = N_PERSON * N_TYPE          # 6
person_of = np.arange(N_ANS) // N_TYPE
type_of = np.arange(N_ANS) % N_TYPE

p_ans = np.full(N_ANS, 1.0 / N_ANS)            # p(a|p)：答案边缘均匀
p_q = np.full((N_PERSON, N_TYPE), 1.0 / N_ANS)  # p(q|p)：6 种问法均匀

# 真实联合：q 由 (person(a), type(a)) 唯一决定
joint_true = np.zeros((N_ANS, N_ANS))          # [a, q]
for a in range(N_ANS):
    q = person_of[a] * N_TYPE + type_of[a]
    joint_true[a, q] = p_ans[a]

p_a = joint_true.sum(axis=1)
p_qm = joint_true.sum(axis=0)
H_a = -np.sum(p_a[p_a > 0] * np.log(p_a[p_a > 0]))
H_q = -np.sum(p_qm[p_qm > 0] * np.log(p_qm[p_qm > 0]))
H_q_given_a = 0.0                              # q 由 a 决定
H_a_given_q = 0.0                              # a 由 q 决定
H_joint = -np.sum(joint_true[joint_true > 0] * np.log(joint_true[joint_true > 0]))
print(f"H(a|p)={H_a:.12f}  H(q|p,a)={H_q_given_a:.12f}  sum={H_a+H_q_given_a:.12f}")
print(f"H(q|p)={H_q:.12f}  H(a|p,q)={H_a_given_q:.12f}  sum={H_q+H_a_given_q:.12f}")
print(f"H(a,q|p)={H_joint:.12f}  chain-rule residual={abs((H_a+H_q_given_a)-(H_q+H_a_given_q)):.3e}")

# ---------- 两个"容量受限"的近似联合 ----------
# 顺序一：先答案后问题。p(a|p) 精确；p(q|p,a) 由答案可直接确定实体与类型 ⇒ 精确。
# joint_true>0 每行只有一个 1，乘以 p(a|p) 即得 p(a|p)·δ(q|a)。
model_a_first = p_ans[:, None] * (joint_true > 0).astype(float)

# 顺序二：先问题后答案。p(q|p) 精确；p(a|p,q) 只能看到"属性类型"，无法把
# 问题中的实体名绑定到答案，故在同类型的两个人之间均分。
model_q_first = np.zeros_like(joint_true)
for q in range(N_ANS):
    t = q % N_TYPE
    cand = (type_of == t)
    model_q_first[cand, q] = (1.0 / N_ANS) * (1.0 / cand.sum())


def kl(p, q):
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


kl_a_first = kl(joint_true, model_a_first)
kl_q_first = kl(joint_true, model_q_first)
print(f"KL(true || answer-first) = {kl_a_first:.3e}")
print(f"KL(true || question-first) = {kl_q_first:.9f}  (ln 2 = {np.log(2):.9f})")

# 绑定准确率：采样后答案是否与问题所指实体一致
def binding_accuracy(model, n=20000):
    flat = model.ravel()
    idx = rng.choice(len(flat), size=n, p=flat / flat.sum())
    a, q = np.unravel_index(idx, model.shape)
    return float(np.mean(person_of[a] == person_of[q]))

acc_a = binding_accuracy(model_a_first)
acc_q = binding_accuracy(model_q_first)
print(f"binding accuracy: answer-first={acc_a:.4f}  question-first={acc_q:.4f}")

# 完全容量的 question-first 模型可以精确等于真实联合，说明差距来自容量而非顺序本身
model_q_first_full = joint_true.copy()
print(f"KL(true || question-first, full capacity) = {kl(joint_true, model_q_first_full):.3e}")

# ---------- 随机解码的必要性：不重复问答对的数量 ----------
ns = np.array([1, 2, 5, 10, 20, 50, 100, 200])
exp_distinct = N_ANS * (1.0 - (1.0 - 1.0 / N_ANS) ** ns)
# 经验核对
emp = []
for n in ns:
    counts = []
    for _ in range(400):
        draws = rng.integers(0, N_ANS, size=n)
        counts.append(len(np.unique(draws)))
    emp.append(np.mean(counts))
emp = np.array(emp)
print("expected distinct pairs:", np.round(exp_distinct, 3).tolist())
print("empirical distinct pairs :", np.round(emp, 3).tolist())
collision = float(np.sum(p_ans ** 2))
print(f"two-sample collision probability = {collision:.6f} (= 1/6)")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
labels = [r"$H(a|p)$", r"$H(q|p,a)$", r"$H(q|p)$", r"$H(a|p,q)$"]
vals = [H_a, H_q_given_a, H_q, H_a_given_q]
colors = ["#2b6cb0", "#90cdf4", "#c05621", "#fbd38d"]
bars = ax.bar(range(4), vals, color=colors)
ax.set_xticks(range(4))
ax.set_xticklabels(labels)
ax.set_ylabel("nats")
ax.set_title("Chain rule: both orders sum to $H(a,q|p)=\\ln 6$")
for i, (b, v) in enumerate(zip(bars, vals)):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=9)
ax.axhline(np.log(6), color="k", ls="--", lw=1, label=r"$\ln 6$")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
ax.bar([0, 1], [kl_a_first, kl_q_first], color=["#2f855a", "#c53030"], width=0.55)
ax.set_xticks([0, 1])
ax.set_xticklabels(["answer first\n$p(a|p)p(q|p,a)$", "question first\n(no entity binding)"])
ax.set_ylabel("KL(true || model)")
ax.set_title("Limited second factor: order decides the gap")
ax.text(0, kl_a_first + 0.02, f"{kl_a_first:.2e}\nacc={acc_a:.2f}", ha="center", fontsize=9)
ax.text(1, kl_q_first + 0.02, f"{kl_q_first:.3f}\nacc={acc_q:.2f}", ha="center", fontsize=9)
ax.grid(axis="y", alpha=0.3)

ax = axes[2]
ax.plot(ns, exp_distinct, "o-", label="sampling: $6(1-(5/6)^n)$")
ax.plot(ns, emp, "s--", label="empirical (400 repeats)")
ax.axhline(1.0, color="k", ls=":", label="deterministic decoding")
ax.set_xscale("log")
ax.set_xlabel("number of decodings $n$")
ax.set_ylabel("distinct QA pairs")
ax.set_title("Non-unique target forces stochastic decoding")
ax.set_ylim(0.5, 6.5)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_01_qa_pair_generation.png", dpi=150, bbox_inches="tight")
print("saved fig_07_01_qa_pair_generation.png")
