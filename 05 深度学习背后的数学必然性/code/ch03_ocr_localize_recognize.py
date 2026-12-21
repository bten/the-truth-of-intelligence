# -*- coding: utf-8 -*-
"""
第3章 3.9 OCR 的定位-切割-识别流水线
合成一张多行文字图：水平投影定位文本行、垂直投影切割字符、滑动窗口模板识别，
报告行定位 IoU、字符切割召回/精确率与字符准确率。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3818)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

GLYPHS = {
    'A': ["01110", "10001", "11111", "10001", "10001"],
    'B': ["11110", "10001", "11110", "10001", "11110"],
    'C': ["01111", "10000", "10000", "10000", "01111"],
    'D': ["11110", "10001", "10001", "10001", "11110"],
    'E': ["11111", "10000", "11110", "10000", "11111"],
    'F': ["11111", "10000", "11110", "10000", "10000"],
    'G': ["01111", "10000", "10111", "10001", "01111"],
    'H': ["10001", "10001", "11111", "10001", "10001"],
}


def make_template(rows):
    b = np.array([[int(c) for c in r] for r in rows], dtype=float)
    img = np.kron(b, np.ones((4, 4)))
    pad = np.pad(img, 1)
    out = sum(pad[i:i + 20, j:j + 20] for i in range(3) for j in range(3)) / 9.0
    return out / (out.max() + 1e-12)


TEMPLATES = {c: make_template(r) for c, r in GLYPHS.items()}
CHARS = list(TEMPLATES.keys())
CHAR_H = CHAR_W = 20
H, W = 180, 260

# ---------------- 1. 合成 4 行文档；第 2、3 行字符故意粘连 ----------------
doc = np.zeros((H, W))
line_specs = [
    dict(y=12, text='ABCDEFG', spacing=26),
    dict(y=58, text='EFGABCD', spacing=18),   # 粘连
    dict(y=104, text='CDEFGAB', spacing=18),  # 粘连
    dict(y=150, text='GABCDEF', spacing=26),
]
gt_lines, gt_chars = [], []
for spec in line_specs:
    y0 = spec['y']
    gt_lines.append((y0, y0 + CHAR_H))
    x = 10
    for ch in spec['text']:
        doc[y0:y0 + CHAR_H, x:x + CHAR_W] = np.maximum(
            doc[y0:y0 + CHAR_H, x:x + CHAR_W], TEMPLATES[ch] * np.random.uniform(0.85, 1.0))
        gt_chars.append((x, y0, x + CHAR_W, y0 + CHAR_H, ch, spec['y']))
        x += spec['spacing']
doc = np.clip(doc + np.random.normal(0, 0.05, doc.shape), 0, 1)

# ---------------- 2. 水平投影定位文本行 ----------------
row_proj = doc.sum(axis=1)
thr = 0.03 * W
on = row_proj > thr
runs, s = [], None
for y, v in enumerate(on):
    if v and s is None:
        s = y
    elif not v and s is not None:
        runs.append([s, y]); s = None
if s is not None:
    runs.append([s, H])
# 合并小间隙并滤掉过矮的行
merged = []
for r in runs:
    if merged and r[0] - merged[-1][1] <= 2:
        merged[-1][1] = r[1]
    else:
        merged.append(r)
det_lines = [(a, b) for a, b in merged if b - a >= 8]


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0


line_ious = []
for gt in gt_lines:
    line_ious.append(max(iou(gt, d) for d in det_lines))

# ---------------- 3. 垂直投影切割字符 ----------------
def segment_line(y0, y1):
    band = doc[y0:y1, :]
    col = band.sum(axis=0)
    on = col > 0.8
    segs, s = [], None
    for x, v in enumerate(on):
        if v and s is None:
            s = x
        elif not v and s is not None:
            segs.append([s, x]); s = None
    if s is not None:
        segs.append([s, W])
    # 合并 <=1 像素的缝隙，去掉 <=1 像素宽的噪点
    out = []
    for seg in segs:
        if out and seg[0] - out[-1][1] <= 1:
            out[-1][1] = seg[1]
        else:
            out.append(seg)
    return [(a, b) for a, b in out if b - a >= 2]


def ncc_map(img, tmpl):
    h, w = tmpl.shape
    if img.shape[0] < h or img.shape[1] < w:
        return np.zeros((1, 1))
    win = sliding_window_view(img, (h, w))
    win = win - win.mean(axis=(2, 3), keepdims=True)
    t = tmpl - tmpl.mean()
    return (win * t).sum(axis=(2, 3)) / (np.sqrt((win ** 2).sum(axis=(2, 3)) * (t ** 2).sum()) + 1e-9)


def classify(patch):
    best = (-2, '?')
    for ch, t in TEMPLATES.items():
        m = ncc_map(patch, t)
        v = float(m.max())
        if v > best[0]:
            best = (v, ch)
    return best[1]


def pad_to(patch, h, w):
    out = np.zeros((h, w))
    hh, ww = min(h, patch.shape[0]), min(w, patch.shape[1])
    out[:hh, :ww] = patch[:hh, :ww]
    return out


# GT 框单字识别（给切割与识别分别打分）
gt_char_acc = np.mean([classify(pad_to(doc[y0:y1, x0:x1], 20, 20)) == ch
                       for x0, y0, x1, y1, ch, _ in gt_chars])

# 切割结果与 GT 匹配
matched_seg = matched_gt = 0
seg_correct_chars = 0
for (ly0, ly1) in det_lines:
    segs = segment_line(ly0, ly1)
    gts = [(x0, x1, ch) for x0, y0, x1, y1, ch, ly in gt_chars if abs(ly - ly0) < 10]
    used = set()
    for a, b in segs:
        hit = None
        for k, (x0, x1, ch) in enumerate(gts):
            if k in used:
                continue
            inter = max(0, min(b, x1) - max(a, x0))
            union = max(b, x1) - min(a, x0)
            if union > 0 and inter / union > 0.5:
                hit = k
                break
        if hit is not None:
            used.add(hit)
            matched_seg += 1
            seg_correct_chars += int(classify(pad_to(doc[ly0:ly1, a:b], 20, 20)) == gts[hit][2])
    matched_gt += len(gts)

n_seg = sum(len(segment_line(a, b)) for a, b in det_lines)
seg_recall = matched_seg / matched_gt
seg_precision = matched_seg / max(1, n_seg)
seg_char_acc = seg_correct_chars / max(1, matched_seg)

# ---------------- 4. 滑动窗口识别（检测 + 分类一步完成） ----------------
def sliding_detect(y0, y1, stride=2, thresh=0.72, min_dist=12):
    band = doc[y0:y1, :]
    dets = []
    for x in range(0, W - CHAR_W + 1, stride):
        patch = band[:, x:x + CHAR_W]
        ch, v = '?', -2
        for c, t in TEMPLATES.items():
            s = float(ncc_map(patch, t).max())
            if s > v:
                v, ch = s, c
        if v >= thresh:
            dets.append((v, x, ch))
    dets.sort(reverse=True)
    kept = []
    for v, x, ch in dets:
        if all(abs(x - kx) >= min_dist for _, kx, _ in kept):
            kept.append((v, x, ch))
    return sorted(kept, key=lambda t: t[1])


sw_tp = sw_fp = sw_char_ok = 0
for (ly0, ly1) in det_lines:
    dets = sliding_detect(ly0, ly1)
    gts = [(x0, ch) for x0, y0, x1, y1, ch, ly in gt_chars if abs(ly - ly0) < 10]
    used = set()
    for v, x, ch in dets:
        hit = None
        for k, (x0, c) in enumerate(gts):
            if k not in used and abs(x - x0) <= 9:
                hit = k
                break
        if hit is None:
            sw_fp += 1
        else:
            used.add(hit)
            sw_tp += 1
            sw_char_ok += int(ch == gts[hit][1])

sw_recall = sw_tp / matched_gt
sw_precision = sw_tp / max(1, sw_tp + sw_fp)
sw_char_acc = sw_char_ok / max(1, sw_tp)

print("=== OCR 流水线：定位 → 切割 → 识别 ===")
print(f"图像 {H}x{W}，4 行 x 7 字；检测到文本行 {len(det_lines)} 条")
print(f"行定位平均 IoU = {np.mean(line_ious):.3f}（最小 {np.min(line_ious):.3f}）")
print(f"字符切割：召回 = {seg_recall:.1%}，精确率 = {seg_precision:.1%}（共 {n_seg} 段）")
print(f"用 GT 框直接识别：单字准确率 = {gt_char_acc:.1%}")
print(f"切割后识别：单字准确率 = {seg_char_acc:.1%}")
print(f"滑动窗口：检测召回 = {sw_recall:.1%}，精确率 = {sw_precision:.1%}，字符准确率 = {sw_char_acc:.1%}")

# ---------------- 5. 配图 ----------------
fig = plt.figure(figsize=(14, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])

ax = fig.add_subplot(gs[0, 0])
ax.imshow(doc, cmap='gray_r', aspect='auto')
for a, b in det_lines:
    ax.add_patch(plt.Rectangle((-1, a), W + 2, b - a, fill=False, ec='tab:green', lw=1.2))
for x0, y0, x1, y1, ch, _ in gt_chars:
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='tab:red', lw=0.6, ls='--'))
ax.set_title('原图：绿色为投影定位行框，红色为字符真值', fontsize=11)
ax.set_xticks([]); ax.set_yticks([])

ax = fig.add_subplot(gs[0, 1])
ax.plot(row_proj, np.arange(H), color='tab:blue', lw=1.2)
ax.axvline(thr, color='tab:red', ls='--', label=f'阈值 {thr:.1f}')
for a, b in det_lines:
    ax.axhspan(a, b, color='tab:green', alpha=0.15)
ax.invert_yaxis()
ax.set_xlabel('每行墨迹总和')
ax.set_ylabel('y')
ax.set_title('水平投影：文本行是连续的墨迹峰', fontsize=11)
ax.legend(fontsize=9)
ax.grid(alpha=0.25)

ax = fig.add_subplot(gs[1, 0])
y0, y1 = det_lines[1] if len(det_lines) > 1 else gt_lines[1]
band = doc[y0:y1, :]
ax.plot(band.sum(axis=0), color='tab:purple', lw=1.2)
for x0, x1, _ in [(x0, x1, ch) for x0, y0_, x1, y1_, ch, ly in gt_chars if abs(ly - y0) < 10]:
    ax.axvspan(x0, x1, color='tab:orange', alpha=0.18)
ax.set_xlabel('x')
ax.set_ylabel('每列墨迹总和')
ax.set_title('垂直投影：间隙列是候选切割线（橙色为真值字框）', fontsize=11)
ax.grid(alpha=0.25)

ax = fig.add_subplot(gs[1, 1])
y0, y1 = det_lines[0] if det_lines else gt_lines[0]
dets = sliding_detect(y0, y1)
ax.imshow(doc[y0:y1, :], cmap='gray_r', aspect='auto')
for v, x, ch in dets:
    ax.add_patch(plt.Rectangle((x, 0), CHAR_W, y1 - y0, fill=False, ec='tab:blue', lw=1.2))
    ax.text(x + 8, -2, ch, color='tab:blue', fontsize=10, ha='center')
ax.set_title(f'滑动窗口检测 + 识别（第一行，检出 {len(dets)} 字）', fontsize=11)
ax.set_xticks([]); ax.set_yticks([])

fig.tight_layout()
fig.savefig(os.path.join(BASE_DIR, 'fig_05_03_ocr_pipeline.png'), dpi=150)
print("图片已保存：" + os.path.join(BASE_DIR, 'fig_05_03_ocr_pipeline.png'))
