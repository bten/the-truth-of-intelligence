# -*- coding: utf-8 -*-
"""6.94 超连接对自注意力动力学的影响：分岔分析
论文：Hyper-Connections and Self-Attention Dynamics: A Bifurcation Analysis (arXiv:2612.04435)

核心：超连接的可学习跨层耦合控制零不动点的双曲性，使表示坍塌稳定性可用
雅可比严格分析。1-stream 连续深度 ODE 给出闭式临界阈值，跨阈值产生
叉形分岔（pitchfork），分离坍塌与逃逸到非平凡稳态。

本脚本数值验证：
  1. 推导 1-stream 连续深度 ODE：dh/dt = -h + a*tanh(h) + c（超连接耦合 a），
     零不动点的稳定性由雅可比 f'(h*)=-1+a*sech^2(h*) 决定；
  2. 临界阈值 a_c=1（当 c=0），a<a_c 时 h=0 稳定（坍塌），a>a_c 时
     h=0 失稳并分岔出两个对称稳定态 +-h*（叉形分岔）；
  3. 分岔图：稳态 h* 随 a 的变化呈现 pitchfork 形状。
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
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))


def f(h, a):
    """1-stream 连续深度向量场：dh/dt = -h + a*tanh(h)。"""
    return -h + a * np.tanh(h)


def jacobian(h, a):
    """雅可比 df/dh = -1 + a*sech^2(h)。"""
    return -1.0 + a / np.cosh(h) ** 2


def find_fixed_points(a, n_guess=2001):
    """在 [-3,3] 扫描找 f(h)=0 的不动点（含恰好落在网格上的根）。"""
    hs = np.linspace(-3, 3, n_guess)
    fs = f(hs, a)
    roots = []
    for i in range(len(hs) - 1):
        if abs(fs[i]) < 1e-12:              # 根恰在网格点
            roots.append(hs[i])
        elif fs[i] * fs[i + 1] < 0:         # 根在区间内
            lo, hi = hs[i], hs[i + 1]
            for _ in range(50):
                mid = (lo + hi) / 2
                if f(lo, a) * f(mid, a) <= 0:
                    hi = mid
                else:
                    lo = mid
            roots.append((lo + hi) / 2)
    # 去重
    roots = sorted(roots)
    uniq = []
    for r in roots:
        if not uniq or abs(r - uniq[-1]) > 1e-6:
            uniq.append(r)
    return uniq


print("=== 超连接分岔 数值验证 ===")
a_c = 1.0
print(f"理论临界阈值 a_c={a_c}（雅可比 at h=0: -1+a）")

# 验证临界阈值：h=0 处雅可比 = -1+a，a=1 时恰好为 0
assert abs(jacobian(0, a_c)) < 1e-12, "a=1 时 h=0 雅可比应为 0（临界）"
assert jacobian(0, 0.5) < 0, "a<1 时 h=0 应稳定（坍塌）"
assert jacobian(0, 1.5) > 0, "a>1 时 h=0 应失稳"

# 分岔图：稳态随 a 变化
a_vals = np.linspace(0.3, 2.5, 60)
stable, unstable = [], []
for a in a_vals:
    roots = find_fixed_points(a)
    for r in roots:
        (stable if jacobian(r, a) < 0 else unstable).append((a, r))

# 叉形分岔：a<1 只有 h=0；a>1 有 h=0（失稳）+ 两个对称稳定态
a_below = 0.6
a_above = 1.8
roots_below = find_fixed_points(a_below)
roots_above = find_fixed_points(a_above)
print(f"a={a_below}<a_c: 不动点={np.round(roots_below,4)}（应只有 0）")
print(f"a={a_above}>a_c: 不动点={np.round(roots_above,4)}（应含 0 与两个对称态）")
assert len(roots_below) == 1 and abs(roots_below[0]) < 1e-6, "a<1 应只有稳定零态"
assert len(roots_above) == 3, "a>1 应分岔为三个不动点"
h_star = max(r for r in roots_above if r > 0)

# 解析条件：由 -h + a tanh(h)=0 得 tanh(h*)=h*/a（超越方程，二分求根）
lo, hi = 1e-6, 5.0
for _ in range(80):
    mid = (lo + hi) / 2
    if np.tanh(mid) - mid / a_above > 0:
        lo = mid
    else:
        hi = mid
theory_h = (lo + hi) / 2
print(f"分岔稳定态 h*={h_star:.4f}，解析条件 tanh(h*)=h*/a 的解={theory_h:.4f}")
assert abs(h_star - theory_h) < 1e-2, "分岔稳定态应满足 tanh(h*)=h*/a"

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

if stable:
    axes[0].scatter([x for x, _ in stable], [y for _, y in stable], c='#2980b9', s=12, label='稳定态')
if unstable:
    axes[0].scatter([x for x, _ in unstable], [y for _, y in unstable], c='#c0392b', s=12, label='不稳定态')
axes[0].axvline(a_c, ls='--', color='gray', label=f'$a_c={a_c}$')
axes[0].set_xlabel('超连接耦合 $a$')
axes[0].set_ylabel('稳态 $h^*$')
axes[0].set_title('叉形分岔（pitchfork）')
axes[0].legend()

hs = np.linspace(-1.5, 1.5, 400)
for a in [0.6, 1.0, 1.8]:
    axes[1].plot(hs, f(hs, a), label=f'a={a}')
axes[1].axhline(0, color='k', lw=0.5)
axes[1].set_xlabel('$h$')
axes[1].set_ylabel('$dh/dt$')
axes[1].set_title('向量场：$a$ 跨越阈值改变稳定性')
axes[1].legend()

plt.tight_layout()
out = os.path.join(HERE, 'fig_06_hyperconnection_bifurcation.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
