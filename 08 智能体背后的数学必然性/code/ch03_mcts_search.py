import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import defaultdict


from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

class MCTSNode:
    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = {}
        self.visits = 0
        self.value = 0.0

def uct_score(parent, child, cpuct=1.414):
    if child.visits == 0:
        return float('inf')
    return child.value / child.visits + cpuct * np.sqrt(np.log(parent.visits) / child.visits)

def select(node):
    while node.children:
        best_child = max(node.children.values(), key=lambda c: uct_score(node, c))
        node = best_child
    return node

def expand(node, possible_actions, state_transition):
    for action in possible_actions(node.state):
        new_state = state_transition(node.state, action)
        node.children[action] = MCTSNode(new_state, parent=node)

def simulate(state, possible_actions, state_transition, is_terminal, evaluate):
    while not is_terminal(state):
        actions = possible_actions(state)
        action = np.random.choice(actions)
        state = state_transition(state, action)
    return evaluate(state)

def backpropagate(node, reward):
    while node:
        node.visits += 1
        node.value += reward
        node = node.parent

def mcts_search(initial_state, possible_actions, state_transition, 
                 is_terminal, evaluate, n_iterations=1000):
    root = MCTSNode(initial_state)
    for _ in range(n_iterations):
        leaf = select(root)
        if not is_terminal(leaf.state):
            expand(leaf, possible_actions, state_transition)
            leaf = select(root)
        reward = simulate(leaf.state, possible_actions, state_transition, is_terminal, evaluate)
        backpropagate(leaf, reward)
    
    best_action = max(root.children, key=lambda a: root.children[a].visits)
    return best_action, root

def greedy_search(initial_state, possible_actions, state_transition, is_terminal, evaluate):
    state = initial_state
    path = []
    while not is_terminal(state):
        actions = possible_actions(state)
        best_action = None
        best_val = float('-inf')
        for action in actions:
            new_state = state_transition(state, action)
            val = evaluate(new_state)
            if val > best_val:
                best_val = val
                best_action = action
        state = state_transition(state, best_action)
        path.append(best_action)
    return path

np.random.seed(42)
GRID_SIZE = 6
GOAL = (5, 5)
OBSTACLES = [(2, 2), (2, 3), (3, 2), (4, 3), (3, 4)]

def possible_actions(state):
    x, y = state
    actions = []
    if x > 0: actions.append('up')
    if x < GRID_SIZE - 1: actions.append('down')
    if y > 0: actions.append('left')
    if y < GRID_SIZE - 1: actions.append('right')
    return actions

def state_transition(state, action):
    x, y = state
    if action == 'up': x -= 1
    elif action == 'down': x += 1
    elif action == 'left': y -= 1
    elif action == 'right': y += 1
    if (x, y) in OBSTACLES:
        return state
    return (x, y)

def is_terminal(state):
    return state == GOAL

def evaluate(state):
    x, y = state
    gx, gy = GOAL
    dist = abs(x - gx) + abs(y - gy)
    return -dist

n_trials = 50
mcts_success = 0
greedy_success = 0
mcts_steps = []
greedy_steps = []

for _ in range(n_trials):
    mcts_action, root = mcts_search((0, 0), possible_actions, state_transition, 
                                      is_terminal, evaluate, n_iterations=200)
    
    state = (0, 0)
    steps = 0
    while not is_terminal(state) and steps < 20:
        actions = possible_actions(state)
        q_vals = {a: root.children[a].value/root.children[a].visits if a in root.children else -100 
                  for a in actions}
        action = max(q_vals, key=q_vals.get)
        state = state_transition(state, action)
        steps += 1
    if state == GOAL:
        mcts_success += 1
    mcts_steps.append(steps)
    
    greedy_path = greedy_search((0, 0), possible_actions, state_transition, is_terminal, evaluate)
    state = (0, 0)
    for action in greedy_path:
        state = state_transition(state, action)
        steps += 1
    if state == GOAL:
        greedy_success += 1
    greedy_steps.append(steps)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.bar(['MCTS思维树搜索', '贪心搜索'], [mcts_success/n_trials*100, greedy_success/n_trials*100], 
        color=['darkblue', 'red'])
ax1.set_ylabel('成功率 (%)')
ax1.set_title('MCTS思维树 vs 贪心搜索 在含障碍物迷宫中的成功率')
ax1.grid(True, alpha=0.3)

ax2.boxplot([mcts_steps, greedy_steps], tick_labels=['MCTS思维树搜索', '贪心搜索'])
ax2.set_ylabel('到达目标步数')
ax2.set_title('到达目标所需步数分布')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_08_03_01.png', dpi=150)
plt.show()

print(f"=== MCTS思维树搜索 vs 贪心搜索验证 ===")
print(f"MCTS 成功率: {mcts_success}/{n_trials} = {mcts_success/n_trials*100:.2f}%")
print(f"贪心搜索成功率: {greedy_success}/{n_trials} = {greedy_success/n_trials*100:.2f}%")
print(f"MCTS 平均步数: {np.mean(mcts_steps):.2f}")
print(f"贪心搜索平均步数: {np.mean(greedy_steps):.2f}")
print()
print(f"图表已保存至 fig_08_03_01.png")