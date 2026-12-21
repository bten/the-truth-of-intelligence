# -*- coding: utf-8 -*-
"""2.11 前沿进展：Seoul Drive Model——可编程驾驶世界模型的一致性缓存
论文：Seoul Drive Model: Turning Real-World Streets into Programmable Driving Worlds
      (arXiv:2612.11222)

核心命题：城市世界模型既要"看起来对"（街景外观），又要"动起来对"（交通流）。
Seoul Drive 把城市尺度交通仿真与视频生成耦合：LLM server agent 把自然语言
what-if 请求编译成可执行程序，client agents 只依据局部观测驾驶，视频生成器
按仿真状态渲染任意车辆视角。

关键数学点一：Consensus Cache 一致性约束。多视角独立生成同一对象时，外观
（颜色/光照）会各自漂移；缓存共享外观 a_j 后，所有视角条件于同一隐状态，
跨视角一致性误差趋零。这是"把系统约束在正确流形上"的直接体现。

关键数学点二：what-if 闭环纠错。设协议参数 θ（如让行提前量），仿真给出
目标达成率 J(θ)；agent 依据仿真结果迭代修正 θ，是一个"提出—验证—修正"
的爬升过程，J 随迭代单调上升。

本脚本数值核验：
  1. 无 Consensus Cache 时同一对象跨视角外观方差随视角数累积；
  2. 有 Cache 时共享隐状态使一致性误差趋零；
  3. what-if 闭环让行成功率随迭代单调上升；
  4. 一致性误差随缓存命中率提高而下降。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)

n_objects = 40
n_views = 10
true_appearance = rng.normal(0, 1, (n_objects, 3))   # 每对象真实外观（颜色/光照）

# (a) 无缓存：每视角独立采样外观，漂移叠加
def consistency_error(cache_hit_rate):
    errs = []
    for k in range(1, n_views + 1):
        views = []
        for v in range(k):
            noise = rng.normal(0, 0.45, (n_objects, 3))
            shared = true_appearance if (rng.random() < cache_hit_rate) else true_appearance + noise
            views.append(shared + (1 - cache_hit_rate) * rng.normal(0, 0.45, (n_objects, 3)))
        views = np.stack(views)               # (k, n_objects, 3)
        errs.append(np.mean(np.std(views, axis=0)))  # 跨视角标准差均值
    return np.array(errs)

err_no_cache = consistency_error(0.0)
err_with_cache = consistency_error(1.0)

# (b) what-if 闭环纠错：救护车让行成功率随迭代上升
def yield_success(theta):
    # theta = 让行提前量（秒）；提前越多成功率越高，但有饱和
    return 1.0 / (1.0 + np.exp(-1.6 * (theta - 2.0)))

theta = 0.0
success_curve = []
lr = 0.9
for it in range(12):
    J = yield_success(theta) + rng.normal(0, 0.01)
    success_curve.append(J)
    theta += lr * (1.0 - J) * 1.2           # 依据仿真反馈爬升
success_curve = np.array(success_curve)

# (c) 一致性误差随缓存命中率
hit_rates = np.linspace(0, 1, 11)
err_vs_hit = []
for h in hit_rates:
    err_vs_hit.append(np.mean(consistency_error(h)[-3:]))
err_vs_hit = np.array(err_vs_hit)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax = axes[0, 0]
ax.plot(range(1, n_views + 1), err_no_cache, 'o-', color='#d62728', label='无缓存（独立生成）')
ax.plot(range(1, n_views + 1), err_with_cache, 's-', color='#2ca02c', label='Consensus Cache（共享外观）')
ax.set_xlabel('视角数'); ax.set_ylabel('跨视角外观一致性误差')
ax.set_title('(a) 无缓存时误差随视角累积，缓存后趋零'); ax.legend(); ax.grid(alpha=.3)

ax = axes[0, 1]
ax.plot(range(1, len(success_curve) + 1), success_curve, 'o-', lw=2, color='#1f77b4')
ax.axhline(1.0, ls='--', color='gray', alpha=.6)
ax.set_xlabel('闭环纠错迭代轮次'); ax.set_ylabel('救护车让行成功率')
ax.set_title(f'(b) what-if 闭环：{success_curve[0]:.2f} → {success_curve[-1]:.2f}'); ax.grid(alpha=.3)

ax = axes[1, 0]
ax.plot(hit_rates, err_vs_hit, 'o-', lw=2, color='#9467bd')
ax.set_xlabel('缓存命中率'); ax.set_ylabel('末段一致性误差')
ax.set_title('(c) 缓存命中率越高，一致性误差越低'); ax.grid(alpha=.3)

ax = axes[1, 1]
thetas = np.linspace(-2, 6, 200)
ax.plot(thetas, yield_success(thetas), lw=2, color='#ff7f0e', label='J(θ) 让行成功率')
ax.axvline(theta, ls='--', color='#2ca02c', label=f'收敛 θ≈{theta:.2f}')
ax.set_xlabel('让行提前量 θ'); ax.set_ylabel('J(θ)')
ax.set_title('(d) 协议参数—目标达成率响应曲线'); ax.legend(); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_02_seoul_drive_consensus.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
assert err_with_cache[-1] < err_no_cache[-1] * 0.1, '缓存应显著降低一致性误差'
assert success_curve[-1] > success_curve[0] + 0.3, '闭环纠错应显著提升成功率'
assert all(success_curve[i+1] >= success_curve[i] - 0.03 for i in range(len(success_curve)-1)), '成功率应近似单调'
assert err_vs_hit[-1] < err_vs_hit[0], '高缓存命中率应降低误差'
print(f'[OK] 一致性误差：无缓存 {err_no_cache[-1]:.3f} → 有缓存 {err_with_cache[-1]:.3f}')
print(f'[OK] 闭环成功率：{success_curve[0]:.2f} → {success_curve[-1]:.2f}')
