"""Seq2Seq 做小学数学应用题：为什么"生成式子"比"判别答案"难这么多。

模型学的是 P(eq | text) = prod_t P(e_t | e_<t, text)，评测却是 1[eval(eq_hat)=ans]。
这中间有两层"折扣"：
1) 表达式的字符串空间远大于答案的取值空间——同一答案对应多个式子；
2) 整式正确要求每个 token 都对，成功率按 p^L 指数衰减。
本脚本枚举 4 个数字、3 个运算符的全部表达式，量化这两层折扣，
并考察"去掉多余括号 / 缩短表达式"对成功率的影响。
"""

import itertools

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUMS = [3, 4, 5, 6]
OPS = ["+", "-", "*", "/"]


def build(perm, ops):
    a, b, c, d = perm
    o1, o2, o3 = ops
    return [f"(({a}{o1}{b}){o2}{c}){o3}{d}",
            f"({a}{o1}({b}{o2}{c})){o3}{d}",
            f"{a}{o1}(({b}{o2}{c}){o3}{d})",
            f"{a}{o1}({b}{o2}({c}{o3}{d}))",
            f"({a}{o1}{b}){o2}({c}{o3}{d})"]


def evaluate(s):
    try:
        v = eval(s, {"__builtins__": {}}, {})
    except (ZeroDivisionError, SyntaxError):
        return None
    if isinstance(v, complex) or not np.isfinite(v):
        return None
    return float(v)


def strip_redundant(s):
    """逐对尝试去掉括号：若数值不变则真的去掉。"""
    cur = s
    pos = 0
    while pos < len(cur):
        if cur[pos] == "(":
            depth = 0
            for j in range(pos, len(cur)):
                if cur[j] == "(":
                    depth += 1
                elif cur[j] == ")":
                    depth -= 1
                    if depth == 0:
                        trial = cur[:pos] + cur[pos + 1:j] + cur[j + 1:]
                        v1, v2 = evaluate(cur), evaluate(trial)
                        if v1 is not None and v2 is not None and abs(v1 - v2) < 1e-12:
                            cur = trial
                            pos = max(pos - 1, 0)
                        break
        pos += 1
    return cur


exprs = {}
for perm in itertools.permutations(NUMS):
    for ops in itertools.product(OPS, repeat=3):
        for s in build(perm, ops):
            v = evaluate(s)
            if v is not None:
                exprs[s] = v

counts_by_value = {}
for v in exprs.values():
    counts_by_value[round(v, 9)] = counts_by_value.get(round(v, 9), 0) + 1
counts = np.array(list(counts_by_value.values()))
print(f"#expressions = {len(exprs)}, #distinct values = {len(counts_by_value)}, "
      f"mean multiplicity = {counts.mean():.3f}, "
      f"single-value fraction = {(counts == 1).mean():.4f}, max = {counts.max()}")

# ---------- 括号冗余与长度 ----------
L_raw = np.array([len(s) for s in exprs])
canon = {strip_redundant(s): v for s, v in exprs.items()}
L_can = np.array([len(s) for s in canon])
print(f"mean length: raw = {L_raw.mean():.2f}, canonical = {L_can.mean():.2f}, "
      f"reduction = {100*(1-L_can.mean()/L_raw.mean()):.1f}%   "
      f"#distinct canonical strings = {len(canon)}")

# ---------- token 级独立近似的成功率 ----------
Ls = np.arange(6, 25)
for p in [0.96, 0.9763, 0.99]:
    print(f"p={p:.4f}: P=p^L hits 0.75 at L* = {np.log(0.75)/np.log(p):.2f}")
print(f"at mean canonical L={L_can.mean():.2f}, p needed for 0.75 = "
      f"{0.75**(1/L_can.mean()):.4f}")

p_ref = 0.9763
print(f"p^L: raw {p_ref**L_raw.mean():.4f} vs canonical {p_ref**L_can.mean():.4f}")

# ---------- 答案级 vs 式子级：单 token 扰动后仍同答案 ----------
keys = list(exprs.keys())
rng = np.random.default_rng(0)
same, valid = 0, 0
trials = 4000
for _ in range(trials):
    s = keys[rng.integers(len(keys))]
    i = int(rng.integers(len(s)))
    ch = s[i]
    if ch.isdigit():
        new = "7" if ch != "7" else "8"
    elif ch in "+-*/":
        new = OPS[int(rng.integers(4))]
    else:
        continue
    t = s[:i] + new + s[i + 1:]
    v1, v2 = evaluate(s), evaluate(t)
    if v1 is not None and v2 is not None:
        valid += 1
        if abs(v1 - v2) < 1e-9:
            same += 1
print(f"single-token perturbation keeps the same value: {same}/{valid} = "
      f"{same/max(valid,1):.4f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.hist(counts, bins=np.arange(0.5, counts.max() + 1.5, 1), color="tab:blue",
        alpha=0.85)
ax.set_xlabel("expressions sharing one answer")
ax.set_ylabel("number of answers")
ax.set_title(f"{len(exprs)} expressions $\\to$ {len(counts_by_value)} values")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
for p, style in [(0.96, "o-"), (0.9763, "s-"), (0.99, "^-")]:
    ax.semilogy(Ls, p ** Ls, style, label=f"p={p}")
ax.axhline(0.75, color="k", ls=":", lw=1)
ax.axvline(L_can.mean(), color="tab:red", ls="--", lw=1,
           label=f"mean L={L_can.mean():.2f}")
ax.set_xlabel("expression length L (chars)")
ax.set_ylabel("P(all tokens correct)")
ax.set_title("Accuracy compounds as $p^L$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
bars_vals = [p_ref ** L_raw.mean(), p_ref ** L_can.mean(), same / max(valid, 1)]
bars_names = ["raw $p^L$", "canonical $p^L$", "value-match"]
bars = ax.bar(bars_names, bars_vals, color=["tab:gray", "tab:green", "tab:orange"])
for bb, v in zip(bars, bars_vals):
    ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center",
            fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_title("Expression-level vs answer-level tolerance")
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_01_seq2seq_math_word.png", dpi=150, bbox_inches="tight")
print("saved fig_07_01_seq2seq_math_word.png")
