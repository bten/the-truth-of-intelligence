# -*- coding: utf-8 -*-
"""
梯度裁剪为什么能加速训练：(L0, L1)-光滑与"有效步长"的投影
（苏剑林《为什么梯度裁剪能加速训练过程？一个简明的分析》 https://spaces.ac.cn/archives/7469）

经典 L-光滑要求 ||grad f(x+dx) - grad f(x)|| <= L||dx|| 对常数 L 成立。
对 f(θ)=θ^4 这不可能：局部 Lipschitz 常数是 12θ^2，无界。

ICLR 2020 的 Relaxed Smoothness 把它换成

    ||grad f(x+dx) - grad f(x)|| <= (L0 + L1||grad f(x)||) ||dx||

即把常数 L 换成随梯度模长线性增长的动态量。此时保证一步下降的条件是

    η < 2/(L0 + L1||g||),        最优步长 η* = 1/(L0 + L1||g||),

于是在梯度大时最优步长 ~ 1/L1，是一个与梯度无关的常数——这正是梯度裁剪

    Δθ = -η g min(1, γ/||g||)

在 ||g|| > γ 时的行为：步长被"投影"到常数盒子 [0, ηγ] 里。
本脚本验证 f(θ)=θ^4 的 (L0,L1) 常数、三种更新的轨迹与每步损失变化。

运行：python ch06_grad_clip_adaptive.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

out_dir = os.path.dirname(os.path.abspath(__file__))


def f(t):
    return t ** 4


def grad(t):
    return 4.0 * t ** 3


L0, L1 = 12.0, 3.0

# ----------------------------------------------------------------------
# 实验一：局部 Lipschitz 常数 12θ^2 与 (L0, L1) 常数
# ----------------------------------------------------------------------
h = 1e-6
thetas = np.array([0.5, 1.0, 2.0, 4.0])
L_emp = np.abs(grad(thetas + h) - grad(thetas)) / h

grid = np.linspace(1e-3, 10, 4000)
ratio_L = 12 * grid ** 2 / (L0 + L1 * np.abs(grad(grid)))
i_best = np.argmax(ratio_L)

# 未裁剪 GD 的稳定性边界（对二次型是 2/L，这里是动态 L）
print("=== (L0, L1) 光滑与梯度裁剪（f=θ^4）===")
print("实测 L(θ) 在 θ=0.5/1/2/4：%s，理论 12θ²：%s"
      % (" / ".join("%.4f" % v for v in L_emp),
         " / ".join("%.4f" % (12 * t * t) for t in thetas)))
print("(L0,L1)=(12,3) 的松弛比 max 12θ²/(12+12θ³) = %.4f（θ=%.4f 取到）"
      % (ratio_L.max(), grid[i_best]))

# ----------------------------------------------------------------------
# 实验二：三种更新轨迹
# ----------------------------------------------------------------------
def run(update, t0=3.0, steps=3000, blow=1e10):
    traj, dL = [t0], []
    for _ in range(steps):
        t = traj[-1]
        tn = t - update(t)
        if not np.isfinite(tn) or abs(tn) > blow:
            traj.append(tn)
            break
        dL.append(f(tn) - f(t))
        traj.append(tn)
    return np.array(traj), np.array(dL)


eta_plain = 0.1
eta_opt = 1.0
gamma = 1.0 / L1            # = 1/3

traj_plain, dL_plain = run(lambda t: eta_plain * grad(t), steps=40)
traj_clip, dL_clip = run(lambda t: eta_opt * grad(t) * min(1.0, gamma / abs(grad(t))))
traj_opt, dL_opt = run(lambda t: grad(t) / (L0 + L1 * abs(grad(t))))


def first_below(traj, x=0.1):
    idx = np.where(np.abs(traj) < x)[0]
    return int(idx[0]) if len(idx) else -1


print("未裁剪 GD(η=0.1)：%d 步后 |θ| = %.3e，ΔL>0 的比例 %.4f，最大 ΔL = %.3e"
      % (len(traj_plain) - 1, abs(traj_plain[-1]),
         (dL_plain > 0).mean(), dL_plain.max()))
print("裁剪 GD(η=1, γ=1/3)：%d 步后 |θ| = %.3e，达 |θ|<0.1 用 %d 步"
      % (len(traj_clip) - 1, abs(traj_clip[-1]), first_below(traj_clip)))
print("裁剪 GD：ΔL>0 的比例 %.4f，最大 ΔL = %.3e，最小 ΔL = %.3e"
      % ((dL_clip > 0).mean(), dL_clip.max(), dL_clip.min()))
print("最优步长 GD：%d 步后 |θ| = %.3e，达 |θ|<0.1 用 %d 步，ΔL>0 的比例 %.4f"
      % (len(traj_opt) - 1, abs(traj_opt[-1]), first_below(traj_opt), (dL_opt > 0).mean()))

# ----------------------------------------------------------------------
# 实验三：有效步长随 |g| 的变化
# ----------------------------------------------------------------------
gs = np.array([0.1, 1.0, 10.0, 100.0, 1e4])
step_clip = np.minimum(gs, gamma)
step_opt = gs / (L0 + L1 * gs)
print("|g|=0.1/1/10/100/1e4：裁剪步长 %s"
      % " / ".join("%.5f" % v for v in step_clip))
print("对应的最优步长 %s" % " / ".join("%.5f" % v for v in step_opt))
print("裁剪/最优 步长比 %s" % " / ".join("%.4f" % (a / b) for a, b in zip(step_clip, step_opt)))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

ax = axes[0]
ax.plot(grid, 12 * grid ** 2, color="#2b6cb0", lw=2, label="$L(θ)=12θ^2$（无界）")
ax.plot(grid, L0 + L1 * np.abs(grad(grid)), color="#c53030", lw=2,
        label="$L_0+L_1|g|=12+12θ^3$")
ax.set_xlabel("$θ$"); ax.set_ylabel("局部光滑常数")
ax.set_title("$θ^4$ 没有常数 $L$，但有 $(L_0,L_1)$")
ax.set_ylim(0, 120); ax.legend(fontsize=9); ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(np.log10(np.abs(traj_plain[:25])), "o-", ms=3, color="#c53030", label="未裁剪 $η=0.1$")
ax.plot(np.log10(np.abs(traj_clip) + 1e-12), "s-", ms=2, color="#2b6cb0", label="裁剪 $η=1, γ=1/3$")
ax.plot(np.log10(np.abs(traj_opt) + 1e-12), "^-", ms=2, color="#2f855a", label="最优 $η_t=1/(L_0+L_1|g|)$")
ax.axhline(np.log10(0.1), color="k", ls=":", lw=1.0)
ax.set_xlabel("步数"); ax.set_ylabel("$\\log_{10}|θ|$")
ax.set_title("未裁剪 4 步发散；裁剪与最优步长都单调下降")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

ax = axes[2]
gg = np.logspace(-2, 5, 400)
ax.plot(np.log10(gg), np.log10(np.minimum(gg, gamma)), color="#2b6cb0", lw=2,
        label="裁剪：$\\min(|g|,γ)$")
ax.plot(np.log10(gg), np.log10(gg / (L0 + L1 * gg)), color="#2f855a", lw=2,
        label="最优：$|g|/(L_0+L_1|g|)$")
ax.axhline(np.log10(1.0 / L1), color="k", ls="--", lw=1.0, label="$1/L_1$")
ax.set_xlabel("$\\log_{10}|g|$"); ax.set_ylabel("$\\log_{10}$ 单步位移")
ax.set_title("大梯度区两者都钉在 $1/L_1$")
ax.legend(fontsize=9); ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_05_06_grad_clip_adaptive.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("图已保存：fig_05_06_grad_clip_adaptive.png")
