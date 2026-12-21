import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(888)
N_patients = 10000

Z = np.random.binomial(1, 0.40, N_patients)

prob_T = np.where(Z == 1, 0.85, 0.15)
T = np.random.binomial(1, prob_T, N_patients)

true_causal_effect = 0.25
base_recovery = 0.70 - 0.60 * Z + true_causal_effect * T
base_recovery = np.clip(base_recovery, 0.0, 1.0)
Y = np.random.binomial(1, base_recovery, N_patients)

naive_surv_T1 = np.mean(Y[T == 1])
naive_surv_T0 = np.mean(Y[T == 0])
naive_diff = naive_surv_T1 - naive_surv_T0

print("=== 辛普森悖论残酷爆发 ===")
print(f"盲目统计吃新药者整体存活率: {naive_surv_T1*100:.2f}%")
print(f"盲目统计没吃药者整体存活率: {naive_surv_T0*100:.2f}%")
print(f"被动观测两组表观差异差值 = {naive_diff*100:.2f}% (天啊！新药看似导致死亡率增加！)")

P_Z1 = np.mean(Z == 1)
P_Z0 = np.mean(Z == 0)

surv_T1_Z0 = np.mean(Y[(T == 1) & (Z == 0)])
surv_T1_Z1 = np.mean(Y[(T == 1) & (Z == 1)])

surv_T0_Z0 = np.mean(Y[(T == 0) & (Z == 0)])
surv_T0_Z1 = np.mean(Y[(T == 0) & (Z == 1)])

do_T1_survival = surv_T1_Z0 * P_Z0 + surv_T1_Z1 * P_Z1
do_T0_survival = surv_T0_Z0 * P_Z0 + surv_T0_Z1 * P_Z1
causal_ate = do_T1_survival - do_T0_survival

print(f"\n=== Pearl 后门准则剥离混杂还原因果真相 ===")
print(f"经过后门干预重加权后，主动给全社会吃药因果存活率 P(Y|do(T=1)) = {do_T1_survival*100:.2f}%")
print(f"经过后门干预重加权后，主动给全社会停药因果存活率 P(Y|do(T=0)) = {do_T0_survival*100:.2f}%")
print(f"计算出的真实因果净提升 ATE = {causal_ate*100:.2f}% (绝对精准还原设定的 +25% 真效!)")

fig, ax = plt.subplots(figsize=(9, 5.5))
labels = ['盲目被动直接关联对比\n(严重混杂倒错)', 'Pearl 后门准则重加权\n(精准还原真正因果 ATE)']
diff_vals = [naive_diff * 100, causal_ate * 100]
bars = ax.bar(labels, diff_vals, color=['crimson', 'mediumseagreen'], width=0.45)
ax.axhline(25.0, color='b', ls='--', lw=2.5, label='我们设定的绝对真实物理因果提升 +25%')
ax.axhline(0, color='k', lw=1.5)

for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval/2, f'{yval:.2f}%', ha='center', va='center', color='white', fontweight='bold', fontsize=13)

ax.set_title('辛普森悖论与后门准则对比：只有斩断后门路径才能触达因果', fontsize=13)
ax.set_ylabel('康复率净提升百分点 (%)', fontsize=11)
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_01_13_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_13_01.png")
