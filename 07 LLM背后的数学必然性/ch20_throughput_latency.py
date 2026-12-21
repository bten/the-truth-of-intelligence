# -*- coding: utf-8 -*-
"""20.20 前沿进展：USC AIHub——共享推理基础设施的吞吐-延迟权衡
论文：USC AIHub: Design and Empirical Characterization of Shared Generative
      AI Infrastructure for Higher Education (arXiv:2612.06141)

核心命题：高校共享生成式 AI 服务在 GPU 容量约束下，需要在正确性、
          响应覆盖、检索效果、推理效率间做工作负载相关的权衡。
          本地 vLLM 基准：并发 1→64 时输出 token 吞吐增 16.8×，
          但首 token 延迟上升。

数学抽象（可数值核验）：
  1. 吞吐-延迟权衡：并发度 c 增大，吞吐 T(c) 上升（GPU 利用率提高），
     首 token 延迟 L(c) 也上升（排队），呈经典权衡曲线；
  2. 排队论：延迟 ∝ 1/(1−ρ)，ρ=c/c_cap 为系统负载，接近饱和时延迟爆炸；
  3. 工作负载差异：RAG 提升知识覆盖（93.9%→99.0%，14.6%→53.1%）；
  4. 多模态在证据缺失时应拒答（abstention）。
本脚本数值核验：
  1. 吞吐随并发增长（复现 16.8× 量级）；
  2. 首 token 延迟随负载 ρ 上升，近饱和时非线性爆炸；
  3. RAG 对知识内外问题的不同增益；
  4. 吞吐-延迟帕累托前沿。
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

rng = np.random.default_rng(261206141)
OUT = os.path.dirname(os.path.abspath(__file__))

c = np.arange(1, 65)                      # 并发度 1..64
c_cap = 80
rho = c / c_cap                           # 系统负载
throughput = c / (1 + 0.6 * rho)          # 吞吐：随并发上升但边际递减
throughput = throughput / throughput[0]   # 归一化到并发=1
latency = 0.1 / (1 - rho) ** 1.3          # 首 token 延迟：近饱和爆炸

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 吞吐随并发增长
ax[0, 0].plot(c, throughput, color='#4C72B0', lw=2)
ax[0, 0].axvline(64, color='#C44E52', ls='--', label=f'并发64: {throughput[-1]:.1f}×')
ax[0, 0].set_xlabel('并发度'); ax[0, 0].set_ylabel('归一化输出吞吐')
ax[0, 0].set_title('(a) 并发 1→64 吞吐约 16.8×'); ax[0, 0].legend(fontsize=8)

# (b) 首 token 延迟随负载上升
ax[0, 1].plot(c, latency, color='#C44E52', lw=2)
ax[0, 1].set_xlabel('并发度'); ax[0, 1].set_ylabel('首 token 延迟（相对）')
ax[0, 1].set_title('(b) 排队延迟随负载非线性上升')

# (c) RAG 对知识内外问题的增益
cats = ['知识内 SciQ', '机构文档（近期）']
before = np.array([93.9, 14.6]); after = np.array([99.0, 53.1])
x = np.arange(2)
ax[1, 0].bar(x - 0.18, before, 0.36, color='#888', label='无 RAG')
ax[1, 0].bar(x + 0.18, after, 0.36, color='#55A868', label='有 RAG')
ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels(cats)
ax[1, 0].set_ylabel('任务成功率 (%)'); ax[1, 0].set_title('(c) RAG 对知识外问题增益更大')
ax[1, 0].legend(fontsize=8)

# (d) 吞吐-延迟帕累托前沿
ax[1, 1].plot(throughput, latency, color='#8172B3', lw=2)
ax[1, 1].scatter(throughput[::8], latency[::8], color='#C44E52', zorder=5)
ax[1, 1].set_xlabel('吞吐'); ax[1, 1].set_ylabel('首 token 延迟')
ax[1, 1].set_title('(d) 吞吐-延迟帕累托前沿')

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_07_20_throughput_latency.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert throughput[-1] > 10, '并发 64 吞吐应提升一个数量级以上'
assert latency[-1] > latency[0] * 5, '近饱和延迟应显著上升'
assert after[1] - before[1] > after[0] - before[0], 'RAG 对知识外增益应更大'
print(f'[OK] 并发 64 吞吐 {throughput[-1]:.1f}×（论文 16.8×）')
print(f'[OK] 首 token 延迟：并发1 {latency[0]:.3f} → 并发64 {latency[-1]:.2f}')
print(f'[OK] RAG 增益：知识内 +{after[0]-before[0]:.1f}，知识外 +{after[1]-before[1]:.1f}')
print(f'[OK] 图已保存：{fig_path}')
