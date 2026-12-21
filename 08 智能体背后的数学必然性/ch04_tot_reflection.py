import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)

chain_depth = 25
single_step_acc = 0.90

cot_success_prob = single_step_acc ** chain_depth
print(f"=== 推理灾难验证 ===")
print(f"每步高达 90% 正确率的大模型，连推 25 步后全程正确幸存概率实测仅为: {cot_success_prob*100:.2f}% (全盘覆没!)")

num_simulations = 500
tot_success_count = 0

for _ in range(num_simulations):
    beam_size = 2
    cur_nodes_validity = [True] * beam_size
    
    for _ in range(chain_depth):
        next_candidates = []
        for is_valid in cur_nodes_validity:
            if not is_valid: continue
            for _ in range(3):
                child_valid = np.random.binomial(1, single_step_acc) == 1
                next_candidates.append(child_valid)
        if not any(next_candidates):
            break
        valid_indices = [i for i, v in enumerate(next_candidates) if v]
        if len(valid_indices) >= beam_size:
            cur_nodes_validity = [True] * beam_size
        else:
            cur_nodes_validity = [True] * len(valid_indices) + [False] * (beam_size - len(valid_indices))
            
    if any(cur_nodes_validity):
        tot_success_count += 1

print(f"思维树 ToT (仅保持每层分支树宽 2) 实测解题成功绝对极限高攀至: {tot_success_count/num_simulations*100:.1f}%!")

initial_errors = 18.0
refine_rounds = 8
eta_contraction = 0.55

errors_history = [initial_errors]
cur_err = initial_errors

for r in range(refine_rounds):
    cur_err = cur_err * eta_contraction + np.random.normal(0, 0.2)
    cur_err = max(0.0, cur_err)
    errors_history.append(cur_err)

fig, ax = plt.subplots(figsize=(9.5, 5.2))
ax.plot(range(refine_rounds + 1), errors_history, 'm-s', lw=3.2, markersize=8, label='自我反思纠错在语义度量空间中的残余错误数')
ax.axhline(0.0, color='g', ls='--', lw=2.5, label='终极无谬误完美不动点解 $\\mathbf{x}^*$')

ax.set_title('语言流形不动点定理：多轮 Self-Refine 反思把错误几何吸缩至极限零域', fontsize=13)
ax.set_xlabel('智能体"批评-重写"循环迭代轮数 Rounds', fontsize=11)
ax.set_ylabel('残余逻辑错误数量 Error Count', fontsize=11)
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_08_04_01.png', dpi=150)
plt.show()

print(f"\n图表已保存至 fig_08_04_01.png")