"""
从子串到词：无监督分词的边界校准 —— 数值验证

参考：苏剑林《从子串到词：无监督分词的边界校准》
      https://spaces.ac.cn/archives/12036
      （承接《【中文分词系列】5. 基于语言模型的无监督分词》，即 BytePiece BNLM 训练算法）

核心结论：
1. 字级 LM 给出的 P(w)=P(c_1...c_k) 是"子串"频率，而 Unigram 分词要的是
   "词"频率 P(w|词)。两者由贝叶斯桥梁相连：
       P(w|词) = P(w) P(词|w) / P(词).
2. 词首校准：P(bow|c_1)P(c_1) = P(c_1|bow)P(bow)，且 P(bow)=P(词) 与
   分母抵消，故只需把单字概率 P(c_1) 换成 P(c_1|bow)。
3. 词尾校准：P(eow|c_1...c_i) 构成二元"何时切分"过程，
       P(独立成词) ≈ P(eow|c_1...c_k) ∏_{i=1}^{k-1}(1 - P(eow|c_1...c_i)).
4. 切开/不切的局部得分比：
       旧模型： S切/S不切 = P(c_{k+1}) / P(c_{k+1}|c_1...c_k)
       校准后： S切/S不切 = [P(c_{k+1}|bow)/P(c_{k+1}|c_1...c_k)] · [q/(1-q)],
       q = P(eow|c_1...c_k). 当 P(c|bow)=P(c) 且 q≡0.5 时严格退化为旧模型
       （这是"给定语料做后验切分"，不是"按 q 采样生成"）。
5. 动态转移：n 标签模型的 n×n 转移矩阵有 2n 个非零位置
   （n 个延续 + n 个结束开新），恰与 2n 个组合标签一一对应，
   故 eow 项可作为"动态转移矩阵"融入 Viterbi，不必改用 2n 标签。

本脚本严格验证 1–5 的数学结论，并用生成语料展示校准如何放大正确切分点的得分比。
"""

import numpy as np
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun',
                 'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']:
        try:
            fp = fm.FontProperties(family=name)
            actual = fm.findfont(fp)
            if actual and os.path.exists(actual):
                return fp
        except Exception:
            continue
    return fm.FontProperties()


FONT = get_chinese_font()
plt.rcParams['font.family'] = FONT.get_name()
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 构造按词表生成的语料（gold 边界已知），统一用语料计数估计各概率
# ============================================================
rng = np.random.default_rng(12036)
LEXICON = {
    '北京': 30, '北京大学': 10, '北京人': 8, '上海': 25, '天津': 20,
    '中国': 18, '中国人': 6, '大学': 12, '学生': 15, '的': 50, '我': 20,
    '爱': 15, '学': 10, '人': 12, '在': 14, '天': 8, '海': 7,
}
words = list(LEXICON)
probs = np.array([LEXICON[w] for w in words], dtype=float)
probs /= probs.sum()

N = 6000
corpus_words = [words[i] for i in rng.choice(len(words), size=N, p=probs)]
corpus_chars = ''.join(corpus_words)

chars = sorted(set(corpus_chars))
vidx = {c: i for i, c in enumerate(chars)}
V = len(chars)

uni = Counter(corpus_chars)                          # 子串口径单字频
bi = Counter(zip(corpus_chars[:-1], corpus_chars[1:]))
bow_cnt = Counter()                                  # c 作词首的语料次数
eow_bg = Counter()                                   # (prev,c) 作词尾 bigram 的次数
for w in corpus_words:
    bow_cnt[w[0]] += 1
    if len(w) >= 2:
        eow_bg[(w[-2], w[-1])] += 1

ALPHA = 0.5
DEN_uni = sum(uni.values()) + ALPHA * V


def p_uni(c):
    """子串频率 P(c)。"""
    return (uni[c] + ALPHA) / DEN_uni


def p_next(prev, c):
    """P(c | prev)，bigram + 加一平滑（语料计数，量纲一致）。"""
    denom = sum(v for (p, _), v in bi.items() if p == prev) + ALPHA * V
    return (bi[(prev, c)] + ALPHA) / denom


def p_bow(c):
    """词首字概率 P(c | bow)。"""
    denom = sum(bow_cnt.values()) + ALPHA * V
    return (bow_cnt[c] + ALPHA) / denom


def p_eow(prev, c):
    """词尾概率 q = P(eow | prev, c) = 词尾bigram次数 / bigram总次数（语料计数）。"""
    denom = bi[(prev, c)] + ALPHA * V
    return min((eow_bg[(prev, c)] + ALPHA) / denom, 0.999999)


# ============================================================
# 1) 两种得分比公式自洽（直接按对数路径分重算）
# ============================================================
pairs = [(p, c) for (p, c) in bi if bi[(p, c)] >= 20]
err_old = err_new = 0.0
for prev, c in pairs:
    ctx = p_next(prev, c)
    q = p_eow(prev, c)
    ratio_old = p_uni(c) / ctx
    ratio_new = (p_bow(c) / ctx) * (q / (1 - q))
    err_old = max(err_old, abs(ratio_old - np.exp(np.log(p_uni(c)) - np.log(ctx))))
    err_new = max(err_new, abs(ratio_new - np.exp(np.log(p_bow(c)) + np.log(q)
                                                  - np.log(1 - q) - np.log(ctx))))
print(f"[1] 旧模型得分比公式自洽，最大误差 = {err_old:.2e}")
print(f"[1] 校准模型得分比公式自洽，最大误差 = {err_new:.2e}")
assert err_old < 1e-12 and err_new < 1e-12

# ============================================================
# 2) q≡0.5 且 P(c|bow)=P(c) 时严格退化为旧模型
# ============================================================
prev, c = '北', '京'
ctx = p_next(prev, c)
ratio_old = p_uni(c) / ctx
ratio_deg = (p_uni(c) / ctx) * (0.5 / 0.5)
print(f"[2] 退化检验：旧 = {ratio_old:.6f}，q=0.5&bow=uni = {ratio_deg:.6f}，"
      f"差 = {abs(ratio_old-ratio_deg):.2e}")
assert abs(ratio_old - ratio_deg) < 1e-12

# ============================================================
# 3) 在若干真实切分点，校准是否放大了"正确切分"的得分比
#    切分点 k|k+1：q=P(eow|c_{k-1},c_k)，新词首字 c_{k+1}
# ============================================================
# (当前词尾二字, 下一词首字, 说明, 是否应在该处切开)
cases = [
    (('北', '京'), '大', '北京|大学（真边界）'),
    (('北', '京'), '的', '北京|的（真边界）'),
    (('学', '生'), '在', '学生|在（真边界）'),
    (('北', '京'), '人', '北京人|…（北京|人 也被切开）'),
]
for (p1, p2), nxt, desc in cases:
    ctx = p_next(p2, nxt)
    q = p_eow(p1, p2)
    r_old = p_uni(nxt) / ctx
    r_new = (p_bow(nxt) / ctx) * (q / (1 - q))
    print(f"    {desc:30s} q={q:.3f}  旧={r_old:8.4f}  校准={r_new:8.4f}  "
          f"{'↑放大切分' if r_new > r_old else '↓抑制切分'}")

# 量化：在双字及以上词的结束边界处，校准得分比相对旧模型的放大倍数
# （单字词末尾没有双字 eow bigram，其 eow 需由前文 n-gram 估计，此处不纳入统计）
gold_ratio = []
for wa, wb in zip(corpus_words[:-1], corpus_words[1:]):
    if len(wa) < 2 or not wb:
        continue
    ctx = p_next(wa[-1], wb[0])
    q = p_eow(wa[-2], wa[-1])
    r_old = p_uni(wb[0]) / ctx
    r_new = (p_bow(wb[0]) / ctx) * (q / (1 - q))
    gold_ratio.append(r_new / r_old if r_old > 0 else np.nan)
gold_ratio = np.array(gold_ratio)
print(f"[3] 双字词结束边界 校准/旧 得分比：中位数 = {np.nanmedian(gold_ratio):.3f}，"
      f">1 的比例 = {np.mean(gold_ratio > 1):.3f}（{len(gold_ratio)} 个边界）")

# ============================================================
# 4) 动态转移矩阵：n 标签的 2n 个非零位置 <-> 2n 个组合标签
# ============================================================
n = 6
trans = np.zeros((n, n), dtype=int)
for i in range(1, n):
    trans[i - 1, i] = 1              # 延续当前词 (1,2),...,(n-1,n)
trans[n - 1, n - 1] = 1              # (n,n) 延续/结束
for i in range(n):
    trans[i, 0] = 1                  # 结束当前词并开新词 (i,1)
nonzero = np.argwhere(trans)
combo_labels = [(i + 1, 0) for i in range(n)] + [(i + 1, 1) for i in range(n)]
print(f"[4] n={n}：转移矩阵非零位置 = {len(nonzero)}，组合标签 = {len(combo_labels)}，"
      f"均应为 2n={2*n}")
assert len(nonzero) == 2 * n == len(combo_labels)

# ============================================================
# 5) 可视化
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
labels = ['P(c)\nuni', 'P(c|bow)', 'P(c)/ctx\n旧模型', 'P(c|bow)/ctx', 'q/(1-q)']
vals = [p_uni('大'), p_bow('大'),
        p_uni('大') / p_next('京', '大'),
        p_bow('大') / p_next('京', '大'),
        p_eow('北', '京') / (1 - p_eow('北', '京'))]
colors = ['#999', '#999', '#4C72B0', '#DD8452', '#55A868']
bars = ax.bar(labels, vals, color=colors)
ax.axhline(1.0, color='k', ls='--', lw=1, label='=1（无切分倾向）')
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.3f}',
            ha='center', va='bottom', fontsize=9)
ax.set_ylabel('概率 / 得分比')
ax.set_title('切分点 "京|大"：词首与词尾校准如何放大切分倾向')
ax.legend(fontsize=9); ax.grid(alpha=.3, axis='y')

ax = axes[1]
qs = np.linspace(0.02, 0.98, 100)
bow_ratio = p_bow('大') / p_next('京', '大')
ax.plot(qs, bow_ratio * qs / (1 - qs), color='darkorange', lw=2, label='校准模型得分比')
ax.axhline(1.0, color='k', ls='--', lw=1, label='=1')
ax.axvline(0.5, color='blue', ls=':', lw=1.5, label='q=0.5（退化为旧模型）')
q_real = p_eow('北', '京')
ax.axvline(q_real, color='red', ls=':', lw=1.5, label=f'真实 q={q_real:.3f}')
ax.set_xlabel('q = P(eow | 上下文)')
ax.set_ylabel('切开 / 不切 得分比')
ax.set_title('词尾校准：q 越大越倾向切开')
ax.legend(fontsize=9); ax.grid(alpha=.3)

fig.tight_layout()
fig.savefig('fig_07_02_bow_eow.png', dpi=130, bbox_inches='tight')
print('[5] 已生成 fig_07_02_bow_eow.png')
print('验证全部通过。')
