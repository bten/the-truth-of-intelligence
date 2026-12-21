"""
Muon优化器指南：快速上手与关键细节
参考：苏剑林《Muon优化器指南：快速上手与关键细节》
      https://spaces.ac.cn/archives/11416

四个版本的唯一区别是 msign(M) 前的缩放因子：
  朴素版      : 1
  KellerJordan: sqrt(max(1, dout/din))
  MuP         : sqrt(dout/din)
  Moonlight   : 0.2 * sqrt(max(dout, din))
其中 msign 的 update RMS 为 sqrt(min(din,dout)/(din*dout))。
Moonlight 版把 update RMS 对齐到 Adam 的 0.2，因此从 Adam 迁移时超参不改；
其余三版需要把学习率放大 0.2*sqrt(d) 倍（方阵近似），即约 10 倍。

运行：python ch06_muon_guide.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

RNG = np.random.default_rng(0)


def msign(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def update_rms(M, factor):
    # msign(M)=U Vt 的奇异值全为 1（M 满秩），故元素平方均值
    # = min(din,dout)/(din*dout) = 1/max(din,dout)，可直接用闭式计算；
    # 这样避免对 4096x4096 矩阵重复做 SVD（原实现超时）。msign 定义保留供小矩阵核对。
    din, dout = M.shape
    return abs(factor) * float(np.sqrt(1.0 / max(din, dout)))


variants = {
    '朴素版': lambda din, dout: 1.0,
    'KellerJordan': lambda din, dout: np.sqrt(max(1.0, dout / din)),
    'MuP': lambda din, dout: np.sqrt(dout / din),
    'Moonlight': lambda din, dout: 0.2 * np.sqrt(max(din, dout)),
}

# ---------- 方阵：更新 RMS 随 hidden size 的变化 ----------
ds = np.array([128, 256, 512, 1024, 2048, 4096])
curves = {name: [] for name in variants}
for d in ds:
    M = RNG.normal(size=(d, d))
    for name, fn in variants.items():
        curves[name].append(update_rms(M, fn(d, d)))

# ---------- 非方阵：四个版本的方向敏感性 ----------
shapes = [(1024, 1024), (1024, 4096), (4096, 1024), (768, 3072), (3072, 768)]
table = {}
for name, fn in variants.items():
    table[name] = [update_rms(RNG.normal(size=(din, dout)), fn(din, dout))
                   for din, dout in shapes]

# ---------- 迁移倍率：对齐 Adam 的 0.2 ----------
ratios = []
for d in ds:
    rms_naive = 1.0 / np.sqrt(d)          # 方阵 msign 的 RMS 解析值
    ratios.append(0.2 / rms_naive)

# ---------- 画图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for name in variants:
    axes[0].loglog(ds, curves[name], 'o-', label=name)
axes[0].axhline(0.2, color='k', ls='--', label='Adam Update RMS ≈ 0.2')
axes[0].set_xlabel('hidden size $d$')
axes[0].set_ylabel('Update RMS')
axes[0].set_title('(a) 方阵：Moonlight 对齐 Adam，其余偏小')
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, which='both')

x = np.arange(len(shapes))
width = 0.2
for i, name in enumerate(variants):
    axes[1].bar(x + (i - 1.5) * width, table[name], width, label=name)
axes[1].set_xticks(x)
axes[1].set_xticklabels([f'{a}×{b}' for a, b in shapes], fontsize=8)
axes[1].set_ylabel('Update RMS')
axes[1].set_title('(b) 非方阵：KellerJordan/MuP 对 din,dout 顺序敏感')
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_05_06_muon_guide.png', dpi=150)
plt.close()

print('=== 方阵 Update RMS ===')
for i, d in enumerate(ds):
    print(f'  d={d:5d}: ' + ', '.join(f'{k}={curves[k][i]:.4f}' for k in variants))
print('=== 学率迁移倍率 0.2/sqrt(1/d) = 0.2*sqrt(d) ===')
for d, r in zip(ds, ratios):
    print(f'  d={d:5d}: {r:.2f}')
print('=== 非方阵 Update RMS ===')
for name in variants:
    print(f'  {name:12s}: ' + ', '.join(f'{v:.4f}' for v in table[name]))
print('图片已保存: fig_05_06_muon_guide.png')
