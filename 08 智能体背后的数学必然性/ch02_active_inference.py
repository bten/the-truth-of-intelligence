import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)

true_state = 0

Z_obs = np.array([
    [0.85, 0.15],
    [0.10, 0.90]
])

T_trans = np.zeros((2, 2, 2))
T_trans[0] = np.array([[0.95, 0.05], [0.05, 0.95]])
T_trans[1] = np.array([[0.05, 0.95], [0.05, 0.95]])

desired_obs_prior = np.array([0.05, 0.95])
belief_state = np.array([0.5, 0.5])

free_energies_history = []
actions_history = []
beliefs_history = [belief_state[1]]

print("=== 主动推断 Active Inference 变分自由能优化闭环启动 ===")

for step in range(12):
    expected_G = []
    for a in [0, 1]:
        pred_belief = belief_state @ T_trans[a]
        pred_obs = pred_belief @ Z_obs
        kl_risk = np.sum(pred_obs * np.log((pred_obs + 1e-9) / (desired_obs_prior + 1e-9)))
        expected_G.append(kl_risk)

    chosen_action = np.argmin(expected_G)
    actions_history.append(chosen_action)

    true_state = np.random.choice([0, 1], p=T_trans[chosen_action][true_state])
    obs_received = np.random.choice([0, 1], p=Z_obs[true_state])

    prior_b = belief_state @ T_trans[chosen_action]
    likelihood = Z_obs[:, obs_received]
    unnormalized_post = prior_b * likelihood
    belief_state = unnormalized_post / np.sum(unnormalized_post)

    beliefs_history.append(belief_state[1])
    cur_free_energy = - np.log(np.sum(prior_b * likelihood) + 1e-9)
    free_energies_history.append(cur_free_energy)

    print(f"步骤 {step+1:2d} | 执行动作: {'主动迈进屋' if chosen_action==1 else '原地发抖'} | 收到观测: {'温暖' if obs_received==1 else '冰寒'} | 主观确信在温暖屋概率: {belief_state[1]*100:.1f}% | 自由能 F = {cur_free_energy:.4f}")

fig, ax1 = plt.subplots(figsize=(10, 5.5))

ax1.plot(range(1, 13), free_energies_history, 'r-o', lw=2.8, markersize=7, label='系统实受变分自由能泛函 $F$ (代表惊讶差度)')
ax1.set_xlabel('智能体感知-行动交互循环步数 Steps', fontsize=11)
ax1.set_ylabel('变分自由能泛函大小 Free Energy $F$', color='red', fontsize=11)
ax1.tick_params(axis='y', labelcolor='red')
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(range(13), beliefs_history, 'b-s', lw=3.2, markersize=6, label='大脑确信所处环境温暖的隐信念概率 $b_t(s=1)$')
ax2.axhline(0.95, color='g', ls='--', lw=2.2, label='智能体生存渴望先验目标上限')
ax2.set_ylabel('信念空间隐概率 $b_t(s=1)$', color='blue', fontsize=11)
ax2.tick_params(axis='y', labelcolor='blue')
ax2.set_ylim(-0.05, 1.08)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

plt.title('变分自由能热力学对偶实证：感知更新大信念，主动行动改变大物理，极速消解惊讶', fontsize=13)
plt.tight_layout()
plt.savefig('fig_08_02_01.png', dpi=150)
plt.show()

print(f"\n图表已保存至 fig_08_02_01.png")