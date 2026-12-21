"""SimSiam 为什么不退化：stop_gradient 把优化拆成快慢两个动力学。

玩具损失 l = 1/2 (phi*theta - theta)^2，phi 是 predictor、theta 是 encoder。
带 stop_gradient 时
    dphi/dt  = -(phi*theta - theta) * theta
    dtheta/dt = -(phi*theta - theta) * phi
不带时 dtheta/dt 多出一项 +(phi*theta - theta)，这一项单独就能把 theta 推到 0。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dt = 1e-3
T = 30000


def simulate(stop_grad, phi0=0.6, theta0=0.1, steps=T, dt=dt):
    phi, theta = phi0, theta0
    phis, thetas = [phi], [theta]
    for _ in range(steps):
        e = phi * theta - theta
        dphi = -e * theta
        dtheta = -e * phi + (0.0 if stop_grad else e)
        phi += dt * dphi
        theta += dt * dtheta
        phis.append(phi)
        thetas.append(theta)
    return np.array(phis), np.array(thetas)


phi_s, theta_s = simulate(True)
phi_f, theta_f = simulate(False)

print(f"stop_gradient : phi_T={phi_s[-1]:.6f}, theta_T={theta_s[-1]:.6f} "
      f"(theta^2-phi^2={theta_s[-1]**2-phi_s[-1]**2:.3e})")
print(f"full gradient : phi_T={phi_f[-1]:.6f}, theta_T={theta_f[-1]:.6f}")

# 理论不变量：stop_gradient 时 d(theta^2 - phi^2)/dt = 0
inv = theta_s ** 2 - phi_s ** 2
print(f"不变量 theta^2-phi^2 的漂移={np.abs(inv - inv[0]).max():.3e}")

# 到达 phi>0.99 的步数
i99 = np.argmax(phi_s > 0.99)
print(f"stop_gradient 下 phi 首次超过 0.99 的步数={i99}")

# 不带 stop_gradient：dtheta/dt = -theta (phi-1)^2 <= 0，单调坍缩
drift = theta_f[1:] - theta_f[:-1]
print(f"full gradient 下 dtheta <= 0 的比例={np.mean(drift <= 1e-15):.4f}，"
      f"theta 单调下降")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(phi_s, theta_s, label="stop_gradient")
ax.plot(phi_f, theta_f, label="full gradient")
ax.set_xlabel(r"predictor $\phi$")
ax.set_ylabel(r"encoder $\theta$")
ax.set_title("Phase portrait")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(np.arange(len(theta_s)) * dt, theta_s, label=r"$\theta$ (stop grad)")
ax.plot(np.arange(len(theta_s)) * dt, phi_s, label=r"$\phi$ (stop grad)")
ax.plot(np.arange(len(theta_f)) * dt, theta_f, "--", label=r"$\theta$ (full grad)")
ax.set_xlabel("time")
ax.set_ylabel("value")
ax.set_title("Fast predictor vs slow encoder")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig_05_09_simsiam_dynamics.png", dpi=150, bbox_inches="tight")
print("saved fig_05_09_simsiam_dynamics.png")
