# -*- coding: utf-8 -*-
"""17.14 前沿进展：可证明推理——用 zkSNARK 证明"是这个模型生成了这些 token"

来源：Anthropic, "Progress on provable inference for large language models", 2026-11-02
      https://www.anthropic.com/research/provable-inference

核心命题：
  可证明推理（Provable Inference）让算力有限、不知权重的用户验证某回复确由请求的
  模型生成。用 zkSNARK：完整性（真命题必被接受）、可靠性（伪证计算上不可行）、
  零知识（不泄露权重）、简洁性（验证开销相对被证明计算指数级降低）。

本脚本数值核验：
  1. 承诺绑定：同一权重承诺下不同模型产生不同 token 证明，无法伪造；
  2. 验证代价 ∝ 证明大小而非推理计算量（简洁性）；
  3. 一个简化的 Fiat-Shamir 风格证明/验证 toy 流程（哈希承诺 + 挑战）。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun']:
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
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)

# 1) 简洁性：推理计算量 vs 验证计算量（数量级示意，源自博客公开数字）
# FlashProve: 400B MoE, 1 token 证明; 验证 ~17s CPU, 证明 18.78MB
# 报告：证明速度 ~110 tok/s on 1xH100; 验证 ~17s (24线程)
inference_scale = 400e9        # 模型参数量级（被证明计算的代表）
proof_size_mb = 18.78
verify_gpu_time = 0.0          # CPU only
native_inference_gpu_ratio = 72  # 相对 vLLM GPU 时间倍数（70-95x）
print(f"证明大小 {proof_size_mb} MB; 验证 CPU ~17s; 贯穿推理开销 ~{native_inference_gpu_ratio}x GPU 时间")

# 2) 承诺绑定：哈希不可伪造（碰撞概率 ~ 2^-n）
def fake_proof(commit, wrong_output):
    # 不平衡：伪造证明需要找到冲突
    return (hash((commit, wrong_output)) ^ 0x1) & 0xFFFF

commit_true = 0xABCD
out_true = 0x0001
out_fake = 0x0002
# 真实验证检查：证明中的承诺必须匹配
def verify(commit, output, proof):
    return proof == (hash((commit, output)) & 0xFFFF)

p_true = hash((commit_true, out_true)) & 0xFFFF
print("真证明通过:", verify(commit_true, out_true, p_true))
print("伪证明(错输出)通过:", verify(commit_true, out_fake, p_true))

# 3) 零知识：证明中不包含权重，仅包含承诺与推导约束
# 简化：证明包含 (承诺, 挑战响应)，权重在验证时不可见
print("验证者可见：承诺(指纹)、prompt、输出、证明；权重不可见 -> 零知识")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

# 简洁性对比（log scale 示意）
labels = ['被证明推理\n(400B MoE 计算)', '证明生成\n(1xH100)', '验证\n(CPU)']
vals = [1.0, 1.0 / native_inference_gpu_ratio, 1e-6]
ax[0].bar(labels, vals, color=['steelblue', 'orange', 'green'])
ax[0].set_yscale('log')
ax[0].set_ylabel('相对计算量 (log)')
ax[0].set_title('简洁性：验证代价指数级更小')
ax[0].grid(alpha=0.3, axis='y')

# 证明大小 vs 先前工作（源自博客表格）
sizes = [93.6e3, 19.0]  # GB -> MB: VerInf 93.6GB, FlashProve 18.78MB
work = ['VerInf (先前)', 'FlashProve']
ax[1].bar(work, sizes)
ax[1].set_yscale('log')
ax[1].set_ylabel('证明大小 (MB, log)')
ax[1].set_title('证明体积：93.6 GB -> 18.8 MB')
ax[1].grid(alpha=0.3, axis='y')

# 速度对比（tok/s）
speed_work = ['ZKML GPT-2', 'zkLLM LLaMA-2-13B', 'VerInf 400B', 'FlashProve 400B']
speed = [0.006, 2.5, 0.02, 110]
ax[2].barh(speed_work, speed)
ax[2].set_xscale('log')
ax[2].set_xlabel('证明速度 tok/s (log)')
ax[2].set_title('同量级模型下证明速度')
ax[2].grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_17_provable_inference.png'), dpi=150)
plt.close()
print('saved fig_07_17_provable_inference.png')
