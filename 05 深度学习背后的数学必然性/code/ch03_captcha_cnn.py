# -*- coding: utf-8 -*-
"""
第3章 3.7 端到端验证码识别 vs 先切割后识别
构造字符模板 + 噪声的合成验证码，用小型卷积核做模板匹配（等价于单层卷积 + softmax），
比较两种方案在字符重叠/粘连时的整串准确率。
"""
import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(2016)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- 1. 5x5 点阵字符模板，放大 4 倍成 20x20 ----------------
GLYPHS = {
    'A': ["01110", "10001", "11111", "10001", "10001"],
    'B': ["11110", "10001", "11110", "10001", "11110"],
    'C': ["01111", "10000", "10000", "10000", "01111"],
    'D': ["11110", "10001", "10001", "10001", "11110"],
    'E': ["11111", "10000", "11110", "10000", "11111"],
    'F': ["11111", "10000", "11110", "10000", "10000"],
    'G': ["01111", "10000", "10111", "10001", "01111"],
    'H': ["10001", "10001", "11111", "10001", "10001"],
    'J': ["00111", "00010", "00010", "10010", "01100"],
    'K': ["10001", "10010", "11100", "10010", "10001"],
}


def make_template(rows):
    """把 5x5 二值点阵放大到 20x20，并做 3x3 均值模糊模拟抗锯齿。"""
    b = np.array([[int(c) for c in r] for r in rows], dtype=float)
    img = np.kron(b, np.ones((4, 4)))
    k = np.ones((3, 3)) / 9.0
    pad = np.pad(img, 1, mode='constant')
    out = sum(k[i, j] * pad[i:i + 20, j:j + 20] for i in range(3) for j in range(3))
    return out / (out.max() + 1e-12)


TEMPLATES = {c: make_template(r) for c, r in GLYPHS.items()}
CHARS = list(TEMPLATES.keys())
CHAR_H, CHAR_W = 20, 20
HEIGHT = 26


def make_captcha(text, overlap, noise=0.12, salt=0.004):
    """按 given overlap（相邻字符重叠像素数）排布 4 个字符。"""
    spacing = CHAR_W - overlap
    start = 8
    width = 2 * start + 3 * spacing + CHAR_W
    img = np.zeros((HEIGHT, width), dtype=float)
    boxes = []
    for i, ch in enumerate(text):
        x = start + i * spacing
        y = 3 + np.random.randint(-2, 3)
        t = TEMPLATES[ch] * np.random.uniform(0.8, 1.0)
        img[y:y + CHAR_H, x:x + CHAR_W] = np.maximum(img[y:y + CHAR_H, x:x + CHAR_W], t)
        boxes.append((x, x + CHAR_W))
    img += np.random.normal(0, noise, img.shape)
    mask = np.random.rand(*img.shape) < salt
    img[mask] = np.random.uniform(0.6, 1.0, mask.sum())
    return np.clip(img, 0, 1), boxes, width


def ncc_map(img, tmpl):
    """归一化互相关：单层卷积核在整图上滑动得到的响应图。"""
    h, w = tmpl.shape
    if img.shape[0] < h or img.shape[1] < w:
        return np.zeros((1, 1))
    win = sliding_window_view(img, (h, w))
    win = win - win.mean(axis=(2, 3), keepdims=True)
    t = tmpl - tmpl.mean()
    num = (win * t).sum(axis=(2, 3))
    den = np.sqrt((win ** 2).sum(axis=(2, 3)) * (t ** 2).sum()) + 1e-9
    return num / den


def best_match(img, x0, x1, maps=None, center=None, sigma=6.0):
    """在 x0..x1 的列窗口内取最大响应；center 给出槽位先验（高斯位置权重）。"""
    if maps is None:
        maps = {ch: ncc_map(img, t) for ch, t in TEMPLATES.items()}
    best = (-2.0, '?', 0)
    for ch, m in maps.items():
        lo = max(0, x0)
        hi = min(m.shape[1], x1)
        if hi <= lo:
            continue
        sub = m[:, lo:hi]
        if center is not None:
            xs = np.arange(lo, hi)
            sub = sub * np.exp(-0.5 * ((xs - center) / sigma) ** 2)[None, :]
        k = np.unravel_index(np.argmax(sub), sub.shape)
        val = float(sub[k])
        if val > best[0]:
            best = (val, ch, lo + k[1])
    return best


def segment_then_recognize(img, width):
    """先切割：垂直投影找 4 段墨迹。段数不等于 4 直接判失败。"""
    col = img.sum(axis=0)
    thr = 0.06 * HEIGHT
    on = col > thr
    runs, s = [], None
    for x, v in enumerate(on):
        if v and s is None:
            s = x
        elif not v and s is not None:
            if x - s >= 3:
                runs.append((s, x))
            s = None
    if s is not None and width - s >= 3:
        runs.append((s, width))
    if len(runs) != 4:
        return '', runs
    maps = {ch: ncc_map(img, t) for ch, t in TEMPLATES.items()}
    pred = ''.join(best_match(img, a - 1, b + 1, maps)[1] for a, b in runs)
    return pred, runs


def whole_image_multi_label(img, boxes, spacing):
    """整图多标签：4 个分类头，各自在期望槽位附近做卷积响应，不做硬切割。"""
    maps = {ch: ncc_map(img, t) for ch, t in TEMPLATES.items()}
    pred = []
    centers = [8 + CHAR_W / 2 + i * spacing for i in range(4)]
    half = spacing / 2 + 7
    for c in centers:
        lo = int(max(0, c - half))
        hi = int(min(img.shape[1], c + half))
        pred.append(best_match(img, lo, hi, maps, center=c, sigma=6.0)[1])
    return ''.join(pred)


# ---------------- 2. 不同重叠程度下比较两种方案 ----------------
OVERLAPS = [0, 2, 4, 6, 8]
TRIALS = 60
seg_acc, multi_acc, seg_slot, multi_slot = [], [], [], []
example = {}

for ov in OVERLAPS:
    seg_ok = multi_ok = seg_hit = multi_hit = 0
    for _ in range(TRIALS):
        text = ''.join(np.random.choice(CHARS, 4))
        spacing = CHAR_W - ov
        img, boxes, width = make_captcha(text, ov)
        p_seg, runs = segment_then_recognize(img, width)
        p_mul = whole_image_multi_label(img, boxes, spacing)
        seg_ok += int(p_seg == text)
        multi_ok += int(p_mul == text)
        seg_hit += sum(a == b for a, b in zip(p_seg, text))
        multi_hit += sum(a == b for a, b in zip(p_mul, text))
        if ov == 6 and 'example' not in example:
            example = dict(text=text, img=img, p_seg=p_seg, p_mul=p_mul, runs=runs, boxes=boxes)
    seg_acc.append(seg_ok / TRIALS)
    multi_acc.append(multi_ok / TRIALS)
    seg_slot.append(seg_hit / (4 * TRIALS))
    multi_slot.append(multi_hit / (4 * TRIALS))

print("=== 合成验证码：先切割后识别 vs 整图多标签 ===")
print(f"字符集 {len(CHARS)} 类，验证码长度 4，每种重叠程度测试 {TRIALS} 张")
print(f"{'重叠像素':>8} | {'切割整串':>8} | {'多标签整串':>10} | {'切割单字':>8} | {'多标签单字':>10}")
for i, ov in enumerate(OVERLAPS):
    print(f"{ov:>8} | {seg_acc[i]:>8.1%} | {multi_acc[i]:>10.1%} | "
          f"{seg_slot[i]:>8.1%} | {multi_slot[i]:>10.1%}")

# 额外：强噪声但无重叠，观察卷积匹配的鲁棒性
strong = []
for noise, salt in [(0.12, 0.004), (0.30, 0.02), (0.45, 0.05)]:
    ok = 0
    for _ in range(80):
        text = ''.join(np.random.choice(CHARS, 4))
        img, _, _ = make_captcha(text, 0, noise=noise, salt=salt)
        p = whole_image_multi_label(img, None, CHAR_W)
        ok += int(p == text)
    strong.append(ok / 80)
print(f"无重叠时噪声 0.12/0.30/0.45 的整串准确率：{strong[0]:.1%} / {strong[1]:.1%} / {strong[2]:.1%}")

# 参数量与切分方案数：整图多标签如何把“切分”从输出端抹掉
conv_params = len(CHARS) * CHAR_H * CHAR_W          # 共享卷积核（模板）权重
head_params = 4 * len(CHARS) + 4                    # 4 个槽位分类头 + 4 个位置先验
img_h, img_w = HEIGHT, 8 * 2 + 3 * CHAR_W + CHAR_W  # 无重叠时的整图尺寸
fc_params = img_h * img_w * 4 * len(CHARS) + 4 * len(CHARS)
n_cuts = math.comb(img_w - 1, 3)                    # 在 W-1 个内部边界里选 3 条切割线
print(f"整图尺寸 {img_h}x{img_w}；共享卷积核参数 {conv_params}，槽位头 {head_params}，"
      f"合计 {conv_params + head_params}")
print(f"等价全连接基线（拉平接 4x{len(CHARS)} 输出）= {fc_params} 参数，"
      f"是前者的 {fc_params / (conv_params + head_params):.1f} 倍")
print(f"显式切分需要枚举的切分方案数 = C({img_w - 1},3) = {n_cuts}；"
      f"整图多标签只需 4 次 argmax，切分被边缘化")

# ---------------- 3. 配图 ----------------
tx = example['text']
fig = plt.figure(figsize=(14, 7.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1])

ax = fig.add_subplot(gs[0, 0])
ax.imshow(example['img'], cmap='gray_r', aspect='auto')
for a, b in example['runs']:
    ax.axvline(a, color='tab:green', lw=1.4)
    ax.axvline(b, color='tab:green', lw=1.4)
ax.set_title(f"重叠 6px 的验证码：真值 {tx}，切割得 {example['p_seg'] or '失败'}", fontsize=11)
ax.set_xticks([]); ax.set_yticks([])

ax = fig.add_subplot(gs[0, 1])
img_clean, _, _ = make_captcha(tx, 6, noise=0.0, salt=0.0)
ax.imshow(img_clean, cmap='gray_r', aspect='auto')
for x in example['boxes']:
    ax.axvline(x[0], color='tab:blue', lw=1, ls='--')
ax.set_title("无噪声时的同一串字符（4 个槽位）", fontsize=11)
ax.set_xticks([]); ax.set_yticks([])

ax = fig.add_subplot(gs[0, 2])
m = ncc_map(example['img'], TEMPLATES[tx[0]])
ax.imshow(m, cmap='viridis', aspect='auto')
kk = np.unravel_index(np.argmax(m), m.shape)
ax.plot(kk[1], kk[0], 'r*', ms=12)
ax.set_title(f"首字符模板 '{tx[0]}' 的卷积响应图", fontsize=11)
ax.set_xticks([]); ax.set_yticks([])

ax = fig.add_subplot(gs[1, :])
ax.plot(OVERLAPS, seg_acc, 'o-', color='tab:red', lw=2, label='先切割后识别（整串正确）')
ax.plot(OVERLAPS, multi_acc, 's-', color='tab:blue', lw=2, label='整图多标签（整串正确）')
ax.plot(OVERLAPS, seg_slot, 'o--', color='tab:red', alpha=0.55, label='先切割后识别（单字正确）')
ax.plot(OVERLAPS, multi_slot, 's--', color='tab:blue', alpha=0.55, label='整图多标签（单字正确）')
ax.set_xlabel('相邻字符重叠像素数')
ax.set_ylabel('准确率')
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.legend(fontsize=10, ncol=2)
ax.set_title('重叠使“切割”失效，而卷积响应仍能逐槽定位', fontsize=12)

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, 'fig_05_03_captcha_cnn.png'), dpi=150)
print("图片已保存：" + os.path.join(BASE_DIR, 'fig_05_03_captcha_cnn.png'))
