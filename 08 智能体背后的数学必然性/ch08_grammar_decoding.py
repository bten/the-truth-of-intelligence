import numpy as np

rng = np.random.default_rng(42)
vocab = ['ACTION', '=', '9', '<EOS>', 'XYZ', 'error']
expected = vocab[:4]
logits = rng.normal(0, 2, (4, len(vocab)))
logits[:, vocab.index('XYZ')] += 3

def sample(z, mask):
    if not mask.any():
        raise ValueError('没有合法词元')
    z = np.where(mask, z, -np.inf)
    weights = np.exp(z - z.max())
    return vocab[rng.choice(len(vocab), p=weights / weights.sum())]

def generate(constrained):
    tokens = []
    for state, z in enumerate(logits):
        mask = np.ones(len(vocab), dtype=bool)
        if constrained:
            mask = np.array(vocab) == expected[state]
        tokens.append(sample(z, mask))
        if tokens[-1] == '<EOS>':
            break
    return tokens

generated_free = generate(False)
generated_constrained = generate(True)
for tokens in (generated_free, generated_constrained):
    print(tokens, '符合固定格式', tokens == expected)

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei','SimHei','DejaVu Sans']
fig, axes = plt.subplots(2, 1, figsize=(9, 4))
for ax, name, result in zip(axes, ['自由采样', '固定语法约束'], [generated_free, generated_constrained]):
    ax.axis('off')
    ax.set_title(name + (' · 通过' if result == expected else ' · 未通过'), loc='left')
    for j, want in enumerate(expected):
        token = result[j] if j < len(result) else '已停止'
        ax.text((j+.5)/4, .52, token, color='white', ha='center', fontsize=13,
                bbox=dict(boxstyle='round,pad=.6', fc='#137665' if token == want else '#ad4932', ec='none'))
        ax.text((j+.5)/4, .12, '期望 ' + want, ha='center')
plt.tight_layout()
plt.savefig('fig_08_08_01.png', dpi=150)
plt.show()