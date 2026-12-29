"""9.7.9 GLM-5.4 循环解码器：78 个存储层展开为 106 个执行槽，两个 KV bank 的
注意力合并与单次 softmax 等价（log-sum-exp 拼接 + 线性上投影可交换）。
来源 https://vllm.ai/blog/2026-12-23-glm54-day0"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(3)

# ---------- (a) 执行槽：prelude 26 + loop 28*2 + coda 24 = 106 ----------
prelude, loop, coda = 26, 28, 24
slots = prelude + 2 * loop + coda
assert slots == 106 and prelude + loop + coda == 78

# ---------- (b) 两个 KV bank 的合并 = 单次 softmax ----------
def part(s, v):
    m = s.max()
    w = np.exp(s - m)
    L = w.sum()
    return m, L, (w @ v) / L

def merge(p1, p2):
    (m1, L1, o1), (m2, L2, o2) = p1, p2
    m = max(m1, m2)
    a1, a2 = L1 * np.exp(m1 - m), L2 * np.exp(m2 - m)
    return (a1 * o1 + a2 * o2) / (a1 + a2)

n1, n2, dv = 2048, 128, 64           # prefix bank 2048，window bank 128
s1 = rng.normal(0, 2.0, n1); s2 = rng.normal(0, 2.0, n2)
v1 = rng.normal(0, 1.0, (n1, dv)); v2 = rng.normal(0, 1.0, (n2, dv))
o_full = np.exp(np.r_[s1, s2] - max(s1.max(), s2.max())) @ np.r_[v1, v2]
o_full = o_full / np.exp(np.r_[s1, s2] - max(s1.max(), s2.max())).sum()
o_merge = merge(part(s1, v1), part(s2, v2))
err = float(np.abs(o_merge - o_full).max())
print('max |merge - single softmax| =', err)
assert err < 1e-12

# 线性上投影 W_UV：先合并再投影 == 先投影再合并
W = rng.normal(0, 1 / np.sqrt(512), (512, dv))
z1 = rng.normal(0, 1, (n1, 512)); z2 = rng.normal(0, 1, (n2, 512))
p1, p2 = part(s1, z1), part(s2, z2)
a = merge(p1, p2) @ W
b1 = part(s1, z1 @ W); b2 = part(s2, z2 @ W)
b = merge(b1, b2)
err_lin = float(np.abs(a - b).max())
print('max |W(merge) - merge(W)| =', err_lin)
assert err_lin < 1e-10

# ---------- (c) 第二周期层的可见键数：top-k 2048 + 自身滑窗 128 ----------
ctx = 1_048_576
keys_second = 2048 + 128
print('second-cycle keys per query:', keys_second, '| full context:', ctx, '| ratio %.1fx' % (ctx / keys_second))

fig = plt.figure(figsize=(12.8, 4.1), layout='constrained')
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])

ax = fig.add_subplot(gs[0])
blocks = [('prelude', 26, '#166075'), ('loop #1', 28, '#db753a'), ('loop #2', 28, '#e8a86b'),
          ('coda', 24, '#47a18a')]
y = 0.0; x0 = 0
for name, w, c in blocks:
    ax.barh(y, w, left=x0, height=0.55, color=c, edgecolor='white')
    ax.text(x0 + w / 2, y + 0.36, name, ha='center', fontsize=8)
    x0 += w
ax.set_xlim(0, 106); ax.set_yticks([])
ax.set_xlabel('execution slot (stored layer reused in loop #2)')
ax.set_title('78 stored layers -> 106 execution slots')
ax.spines[['right', 'top', 'left']].set_visible(False)

ax = fig.add_subplot(gs[1])
errs = []
for trial in range(60):
    ps1 = rng.normal(0, 2.0, 2048); ps2 = rng.normal(0, 2.0, 128)
    vv1 = rng.normal(0, 1, (2048, 8)); vv2 = rng.normal(0, 1, (128, 8))
    ss = np.r_[ps1, ps2]; mx = ss.max(); wv = np.exp(ss - mx)
    full = (wv @ np.r_[vv1, vv2]) / wv.sum()
    mm = merge(part(ps1, vv1), part(ps2, vv2))
    errs.append(np.abs(mm - full).max())
errs = np.array(errs)
ax.hist(np.log10(errs + 1e-18), bins=20, color='#166075')
ax.set(xlabel=r'$\log_{10}$ max abs error', ylabel='trials', title='Merge equals single softmax (60 trials)')
ax.grid(alpha=.2)

ax = fig.add_subplot(gs[2])
ax.bar([0, 1], [ctx, keys_second], color=['#95a5a6', '#166075'])
ax.set_yscale('log'); ax.set_xticks([0, 1])
ax.set_xticklabels(['1M context', '2048 + 128'])
for x, v in zip([0, 1], [ctx, keys_second]):
    ax.text(x, v * 1.25, f'{v:,}', ha='center', fontsize=8)
ax.set(ylabel='keys scored per query', title=f'Second-cycle attention span: {ctx / keys_second:.0f}x fewer')
ax.spines[['right', 'top']].set_visible(False)

fig.savefig(Path(__file__).with_name('fig_07_22_glm54_looped.png'), dpi=150)
print('saved fig_07_22_glm54_looped.png')
