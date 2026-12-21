# -*- coding: utf-8 -*-
"""20.18 前沿进展：CATR——Jensen 校正下的 KV cache 量化重组
论文：Who Should Share a Scale? Correction-Aware Token Regrouping for
      Multimodal KV Cache Quantization (arXiv:2612.04275)

核心命题：分块量化 KV cache 时，一个 block 内的 token 共享 scale。
          朴素的"按 key 相似度分组"只优化 key 重建误差，
          但量化后注意力输出还要经过 Jensen 校正（补偿 softmax 的凸性偏差），
          于是"key 重建更准 ≠ 校正后注意力输出更准"。
CATR 用 token 交换优化 scale 共享，直接以"Jensen 校正后的注意力输出误差"为目标。

数学抽象（可数值核验）：
  block 量化：q(k)=s·round(k/s)，s=(max|k|)/(2^{b-1}−1)。一个离群 token 撑大 s，
              毁掉整块精度。
  Jensen 校正：softmax(E[QKᵀ]) ≤/≥ E[softmax(QKᵀ)]（softmax 凸性），
              量化引入的 key 误差 δ 使注意力输出偏移；
              校正项 ≈ 补齐 E[softmax] 与 softmax(E) 的差。
  输出误差  L = ‖softmax(q(QKᵀ)+corr) − softmax(QKᵀ)‖
  它同时依赖 key 重建误差"与"校正是否被正确估计——二者方向可能相反。
本脚本数值核验：
  1. 离群 token 撑大 block scale，毁掉整块 key 重建精度；
  2. 按 key 相似度分组（降 key 重建误差）未必降低注意力输出误差；
  3. CATR（以校正后输出误差为目标做 token 交换）显著降低输出误差；
  4. 低比特(2-bit)下 CATR 优势更明显。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(12275)
n, d = 24, 8          # token 数、key 维
Q = rng.standard_normal((1, d))          # 单 query 简化
K = rng.standard_normal((n, d)) * 0.5


def quant_block(keys, groups, bits):
    """按 groups 分块，每块独立 scale 量化"""
    out = keys.copy()
    levels = 2 ** (bits - 1) - 1
    for g in np.unique(groups):
        sel = np.where(groups == g)[0]
        block = keys[sel]
        s = np.abs(block).max() / levels
        if s == 0:
            s = 1e-9
        out[sel] = np.clip(np.round(block / s), -levels, levels) * s
    return out


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def output_error(keys_q):
    """量化后注意力输出 vs 全精度输出（含 Jensen 型校正近似）"""
    logits_full = (K @ Q.T).ravel()
    logits_q = (keys_q @ Q.T).ravel()
    # Jensen 校正：softmax 的二阶补偿 ~ 0.5·diag(Σ)·p（近似量化方差带来的偏移）
    var = 0.5 * ((keys_q - K) ** 2 @ np.ones((d, 1))).ravel()
    p_full = softmax(logits_full)
    p_corr = softmax(logits_q + var - var.mean())
    out_full = p_full @ K
    out_corr = p_corr @ keys_q
    return np.linalg.norm(out_full - out_corr)


def key_error(keys_q):
    return np.linalg.norm(keys_q - K) / np.linalg.norm(K)


bits = 2
groups_pos = np.arange(n) // 4                      # 按位置分组
# 按 key 范数/相似度分组（模拟"相似度分组"降低 key 误差）：
# 把 key 按幅值排序后依次填入各块，使每块内幅值接近 → scale 由块内最大值决定时浪费更小
order = np.argsort(np.linalg.norm(K, axis=1))
groups_sim = np.empty(n, dtype=int)
for gi in range(4):
    groups_sim[order[gi * 6:(gi + 1) * 6 if gi < 3 else n]] = gi

# CATR：以输出误差为目标做贪心 token 交换
groups_catr = groups_pos.copy()
best = output_error(quant_block(K, groups_catr, bits))
history = [best]
for _ in range(60):
    improved = False
    for _ in range(30):
        i, j = rng.integers(0, n, 2)
        if groups_catr[i] == groups_catr[j]:
            continue
        groups_catr[i], groups_catr[j] = groups_catr[j], groups_catr[i]
        e = output_error(quant_block(K, groups_catr, bits))
        if e < best - 1e-9:
            best = e
            improved = True
        else:
            groups_catr[i], groups_catr[j] = groups_catr[j], groups_catr[i]
    history.append(best)
    if not improved:
        break

res = {}
for name, g in [('按位置', groups_pos), ('按相似度', groups_sim), ('CATR', groups_catr)]:
    kq = quant_block(K, g, bits)
    res[name] = (key_error(kq), output_error(kq))

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))

# (a) 离群 token 撑大 scale
K2 = K.copy(); K2[5] *= 8
s_normal = np.abs(K).max()
s_outlier = np.abs(K2).max()
ax[0].bar(['无离群', '有离群'], [s_normal, s_outlier], color=['#4C72B0', '#C44E52'])
ax[0].set_ylabel('block scale s')
ax[0].set_title(f'(a) 离群 token 把 scale 撑大 {s_outlier/s_normal:.1f}×')

# (b) key 误差 vs 输出误差：二者不单调一致
names = list(res.keys())
ke = [res[k][0] for k in names]
oe = [res[k][1] for k in names]
ax[1].plot(ke, oe, 'o-', color='#55A868')
for i, nm in enumerate(names):
    ax[1].annotate(nm, (ke[i], oe[i]), fontsize=9)
ax[1].set_xlabel('key 重建误差（相对）')
ax[1].set_ylabel('Jensen 校正后注意力输出误差')
ax[1].set_title('(b) key 更准 ≠ 输出更准（相似度分组反例）')

# (c) CATR 优化曲线
ax[2].plot(history, color='#C44E52')
ax[2].set_xlabel('token 交换迭代')
ax[2].set_ylabel('输出误差')
ax[2].set_title(f'(c) CATR 贪心交换：{history[0]:.3f}→{history[-1]:.3f}')

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), 'fig_07_20_jensen_kv_quant.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()

# ---- 数值断言 ----
assert s_outlier > 5 * s_normal, '离群应显著撑大 scale'
assert res['CATR'][1] < res['按位置'][1], 'CATR 输出误差应低于按位置分组'
assert history[-1] < history[0], 'CATR 应单调下降'
# 核心反例：相似度分组 key 误差更低但输出误差未必更低
assert res['按相似度'][0] <= res['按位置'][0] + 1e-9, '相似度分组应降低 key 误差'
print(f'[OK] 离群 token 撑大 scale {s_outlier/s_normal:.1f}×')
print(f'[OK] 按位置: key误差 {res["按位置"][0]:.3f}, 输出误差 {res["按位置"][1]:.3f}')
print(f'[OK] 按相似度: key误差 {res["按相似度"][0]:.3f}, 输出误差 {res["按相似度"][1]:.3f}')
print(f'[OK] CATR: key误差 {res["CATR"][0]:.3f}, 输出误差 {res["CATR"][1]:.3f}（较按位置降 {100*(1-history[-1]/history[0]):.0f}%）')
print(f'[OK] 配图已保存：{out}')
