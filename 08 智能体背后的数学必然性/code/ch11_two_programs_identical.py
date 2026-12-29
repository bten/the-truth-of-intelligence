"""4.3.17 代码渲染视频的不可识别性：两段不同程序生成逐字节相同的帧。
来源 https://huggingface.co/blog/BreadStudio/two-programs-one-video"""
from pathlib import Path
import hashlib
import difflib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HEAD_A = '''import numpy as np
def render(seed):
    T, S = 16, 24
    out = np.zeros((T, S, S), dtype=np.uint8)
    for t in range(T):
        for y in range(S):
            for x in range(S):
                out[t, y, x] = (x * 3 + y * 5 + t * 7 + seed * 11) % 256
    return out
'''
HEAD_B = '''import numpy as np
def render(seed):
    T, S = 16, 24
    t, y, x = np.meshgrid(np.arange(T), np.arange(S), np.arange(S), indexing="ij")
    return ((x * 3 + y * 5 + t * 7 + seed * 11) % 256).astype(np.uint8)
'''


def run_program(src, seed):
    ns = {}
    exec(compile(src, '<program>', 'exec'), ns)
    return ns['render'](seed)


sim = difflib.SequenceMatcher(None, HEAD_A, HEAD_B).ratio()
print('source character similarity: %.3f' % sim)

frames = {}
for seed in (0, 7):
    A = run_program(HEAD_A, seed)
    B = run_program(HEAD_B, seed)
    assert np.array_equal(A, B)
    assert hashlib.sha256(A.tobytes()).hexdigest() == hashlib.sha256(B.tobytes()).hexdigest()
    frames[seed] = A
print('seed 0 and 7: two programs -> byte-identical frames; sha256 match')

# ---------- 检测器：从输出帧的特征判别"人写 / AI 写" ----------
def feats(F):
    F = F.astype(np.float64)
    gx = np.abs(np.diff(F, axis=2)).mean()
    gy = np.abs(np.diff(F, axis=1)).mean()
    return np.array([F.mean(), F.std(), gx, gy])


seeds = np.arange(120)
X = np.array([feats(run_program(HEAD_A, int(s))) for s in seeds])
# A 版与 B 版的特征逐条相同（因为帧逐字节相同）
same = all(np.array_equal(X[i], feats(run_program(HEAD_B, int(s)))) for i, s in enumerate(seeds))
assert same
rng = np.random.default_rng(0)
accs = []
for _ in range(200):
    idx = rng.permutation(len(seeds))
    tr, te = idx[:80], idx[80:]
    # 质心分类器：两类特征完全相同 -> 两个质心相同
    c = X[tr].mean(0)
    pred = np.abs(X[te] - c).sum(1) >= np.median(np.abs(X[te] - c).sum(1))
    lab = rng.integers(0, 2, len(te))           # 作者标签与输出无关
    accs.append((pred == lab).mean())
accs = np.array(accs)
print('detector accuracy mean %.3f (all pairs share identical features)' % accs.mean())

fig, axes = plt.subplots(1, 3, figsize=(12.6, 4), layout='constrained')
ax = axes[0]
ax.imshow(frames[0][0], cmap='viridis')
ax.set_title('Frame 0, seed 0 (A and B identical)')
ax.set_xticks([]); ax.set_yticks([])

ax = axes[1]
ax.bar([0, 1], [sim, 1.0], color=['#95a5a6', '#166075'], width=0.55)
ax.set_xticks([0, 1]); ax.set_xticklabels(['code text\nsimilarity', 'output bytes\nidentical'])
ax.set(ylim=(0, 1.05), ylabel='score', title='Different programs, same video')
for x, v in zip([0, 1], [sim, 1.0]):
    ax.text(x, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)

ax = axes[2]
ax.hist(accs, bins=20, color='#db753a')
ax.axvline(0.5, ls='--', color='#166075')
ax.set(xlabel='detector accuracy', ylabel='random label draws', title='Output-based detector is at chance')
ax.grid(alpha=.2)

for a in axes[1:]:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_08_11_two_programs.png'), dpi=150)
print('saved fig_08_11_two_programs.png')
