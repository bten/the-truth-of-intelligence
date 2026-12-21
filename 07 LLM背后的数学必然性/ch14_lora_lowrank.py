"""验证 microsoft/LoRA 的数学核心：权重更新的内在低秩与 Eckart-Young 最优截断。

微调把权重更新约束为低秩分解：W + ΔW = W + BA，B∈R^{d×r}, A∈R^{r×k}, r<<min(d,k)。
其必然性来自"任务适配的内在维度很低"：预训练权重已含通用特征，下游任务只需在
少数方向上旋转。Eckart-Young 定理保证：秩 r 的最优近似是保留前 r 个奇异值。

本脚本纯 NumPy 验证：
1. 对秩-r 真值更新 ΔW=UV^T，LoRA 用 r 秩精确恢复（误差 ~0），满秩微调过参数化；
2. 参数量 d×k → r(d+k)，随 r 线性下降；
3. 秩不足时误差 = 被截断的奇异值尾部平方和（Eckart-Young），随奇异值衰减；
4. 推理时 W+BA 可合并，输出与原更新逐元素相等。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(47)

d, k = 128, 128
# 真值更新：秩 r_true 的矩阵，奇异值快速衰减
r_true = 8
U = np.linalg.qr(rng.normal(size=(d, r_true)))[0]
V = np.linalg.qr(rng.normal(size=(k, r_true)))[0]
svals = np.exp(-np.arange(r_true) * 0.6)  # 衰减奇异值
Delta = (U * svals) @ V.T
W0 = rng.normal(0, 0.02, (d, k))  # 预训练权重
X = rng.normal(0, 1, (k, 512))    # 输入

print("=== 1. LoRA 精确恢复秩-r 更新 ===")
# SVD 截断到 r_true 秩（B=U*S, A=V^T 的可分离形式）
Uf, Sf, Vtf = np.linalg.svd(Delta, full_matrices=False)
r = r_true
B = Uf[:, :r] * Sf[:r]
A = Vtf[:r, :]
Delta_lora = B @ A
err = np.linalg.norm(Delta - Delta_lora) / np.linalg.norm(Delta)
print(f"秩 {r} LoRA 恢复误差 = {err:.2e} (应≈0)")
print(f"输出误差 ||(W0+ΔW)X - (W0+BA)X|| = {np.linalg.norm((Delta-Delta_lora)@X):.2e}")

# ---- 2. 参数量 ----
full_params = d * k
lora_params = r * (d + k)
print("\n=== 2. 参数量对比 ===")
print(f"全量微调 d*k = {full_params}, LoRA r(d+k) = {lora_params}, "
      f"压缩比 = {full_params/lora_params:.1f}× ({100*lora_params/full_params:.2f}%)")

# ---- 3. Eckart-Young：秩不足时的误差 = 截断奇异值尾部 ----
print("\n=== 3. Eckart-Young 最优截断 ===")
rs = [1, 2, 4, 6, 8, 16]
errs, tails = [], []
for rr in rs:
    Br = Uf[:, :rr] * Sf[:rr]
    Ar = Vtf[:rr, :]
    Dr = Br @ Ar
    e = np.linalg.norm(Delta - Dr) / np.linalg.norm(Delta)
    tail = np.sqrt(np.sum(Sf[rr:] ** 2)) / np.linalg.norm(Sf)
    errs.append(e); tails.append(tail)
    print(f"r={rr:2d}: 实际相对误差={e:.6f}, 奇异值尾部={tail:.6f} (应相等)")

# ---- 4. 合并推理无延迟 ----
W_merged = W0 + Delta_lora
out_lora = W_merged @ X
out_full = (W0 + Delta) @ X
print("\n=== 4. 合并推理 ===")
print(f"合并后输出 vs 全量更新输出最大差 = {np.max(np.abs(out_lora-out_full)):.2e} (零延迟)")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
ax.semilogy(rs, errs, 'o-', color='tab:blue', label='实际误差')
ax.semilogy(rs, tails, 's--', color='tab:red', label='奇异值尾部(Eckart-Young)')
ax.set_xlabel('秩 r'); ax.set_ylabel('相对误差'); ax.set_title('(a) 秩不足误差=截断尾部'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
r_grid = np.arange(1, 33)
ax.plot(r_grid, d * k * np.ones_like(r_grid), 'k--', label='全量 d×k')
ax.plot(r_grid, r_grid * (d + k), 'tab:green', lw=2, label='LoRA r(d+k)')
ax.set_xlabel('秩 r'); ax.set_ylabel('参数量'); ax.set_title('(b) 参数量随 r 线性增长'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(Sf, 'o-', color='tab:purple')
ax.axvline(r - 0.5, color='r', ls='--', label=f'保留 r={r}')
ax.set_xlabel('奇异值序号'); ax.set_ylabel('奇异值'); ax.set_yscale('log')
ax.set_title('(c) 适配更新的奇异值谱（快速衰减）'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_07_14_lora_lowrank.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
