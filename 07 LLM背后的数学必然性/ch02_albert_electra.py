"""ALBERT 与 ELECTRA 各自压的是什么：参数/算力/监督信号的三本账。

ALBERT 的两招都只改"不同参数的个数"：
  - 层间共享：L 层的参数从 L*P_layer 变成 P_layer；
  - 嵌入分解：V*d 变成 V*E + E*d。
计算图没变（每层照样前向一次），所以 FLOPs 一模一样。

ELECTRA 把 MLM 的"生成"换成"替换检测"：每个位置都给出 0/1 标签，
但判别器的最优解 D(x)=p/(p+q) 随生成器变强而趋于 1/2，监督信号按 (1-a) 衰减。

本脚本算三本账：参数、FLOPs/访存、每位置监督信号与标签密度。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 1. 参数账本 ----------
V = 21128          # 中文 BERT 词表
d = 768            # hidden
L = 12             # 层数
E = 128            # ALBERT 的嵌入维度

emb_bert = V * d
layer = 4 * d ** 2 + 8 * d ** 2          # attention 4d^2 + FFN 8d^2
bert = emb_bert + L * layer

emb_albert = V * E + E * d
albert = emb_albert + layer

print(f"BERT-base : emb={emb_bert/1e6:.2f}M  layers={L*layer/1e6:.2f}M  "
      f"total={bert/1e6:.2f}M")
print(f"ALBERT-base: emb={emb_albert/1e6:.3f}M  layers={layer/1e6:.2f}M  "
      f"total={albert/1e6:.3f}M   ratio={bert/albert:.2f}x")

# FLOPs 与访存：计算图相同 => 乘加次数相同；参数读数不同
flops_bert = 2 * L * layer               # 每 token 的乘加（只算块内）
flops_albert = 2 * L * layer
print(f"per-token FLOPs: BERT={flops_bert/1e6:.2f}M  ALBERT={flops_albert/1e6:.2f}M  "
      f"ratio={flops_bert/flops_albert:.3f}")
print(f"weight bytes (fp32): BERT={4*bert/1e6:.2f}MB  ALBERT={4*albert/1e6:.2f}MB  "
      f"ratio={bert/albert:.2f}")

# 若耗时 = 算力部分 + 访存部分，则共享权重能省掉的只是访存部分
speedups = []
for mem_share in [0.0, 0.1, 0.2, 0.5]:
    t_bert = (1 - mem_share) + mem_share
    t_albert = (1 - mem_share) + mem_share / (bert / albert)
    speedups.append((mem_share, t_bert / t_albert))
    print(f"memory-bound share={mem_share:.1f}: max speedup={t_bert/t_albert:.2f}x")

# ---------- 2. ELECTRA：每位置的监督信号 ----------
# 生成器以概率 a 给出正确 token，否则在 V-1 个 token 上均匀（简化）
def disc_signal(a, V=V):
    p_true = 1.0
    q_true = a + (1 - a) / V
    q_wrong = (1 - a) / V
    D_true = p_true / (p_true + q_true)
    D_wrong = 0.0 / (0.0 + q_wrong)      # 错 token 在数据里从不出现
    return D_true, D_wrong


for a in [0.5, 0.7, 0.9, 0.95, 0.99]:
    Dt, Dw = disc_signal(a)
    print(f"gen acc={a:.2f}: D*(true)={Dt:.4f}  |D-1/2|={abs(Dt-0.5):.4f}  "
          f"D*(wrong)={Dw:.1f}")

# ---------- 3. 标签密度 ----------
seq = 512
mlm_tokens = int(0.15 * seq)
print(f"label density: MLM={mlm_tokens}/{seq}  RTD={seq}/{seq}  "
      f"ratio={seq/mlm_tokens:.2f}x")
print(f"CE cost per token: MLM=V classes on {mlm_tokens} pos -> "
      f"{mlm_tokens*V/1e3:.1f}K logits; RTD=2 classes on {seq} pos -> {2*seq} logits")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.bar(["BERT\nembed", "BERT\nlayers", "ALBERT\nembed", "ALBERT\nlayers"],
       [emb_bert / 1e6, L * layer / 1e6, emb_albert / 1e6, layer / 1e6],
       color=["tab:gray", "tab:gray", "tab:green", "tab:green"])
ax.set_ylabel("parameters (M)")
ax.set_title(f"{bert/1e6:.1f}M $\\to$ {albert/1e6:.2f}M ({bert/albert:.1f}x fewer)")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
accs = np.linspace(0.0, 0.999, 200)
sig = [abs(disc_signal(a)[0] - 0.5) for a in accs]
ax.plot(accs, sig, lw=2)
for a in [0.5, 0.7, 0.9, 0.99]:
    ax.plot([a], [abs(disc_signal(a)[0] - 0.5)], "ko", ms=4)
ax.set_xlabel("generator accuracy $a$")
ax.set_ylabel(r"$|D^*-1/2|$ on true tokens")
ax.set_title("RTD signal decays as $\\approx (1-a)/2$")
ax.grid(alpha=0.3)

ax = axes[2]
ax.bar(["MLM (15%)", "RTD (100%)"], [mlm_tokens, seq],
       color=["tab:blue", "tab:orange"])
ax.set_ylabel("supervised positions per 512 tokens")
ax.set_title(f"label density {seq/mlm_tokens:.2f}x higher")
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_02_albert_electra.png", dpi=150, bbox_inches="tight")
print("saved fig_07_02_albert_electra.png")
