"""Reproducible 2D navigation benchmark. Coordinates are (row, column)."""
from collections import deque
from dataclasses import dataclass
import heapq
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    BaseEnv = gym.Env
except ImportError:
    # The core benchmark also runs without Gymnasium; install it for Gym tooling.
    gym = spaces = None
    BaseEnv = object

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
SCENARIOS = ('normal', 'noise', 'partial', 'goal_change')

@dataclass(frozen=True)
class Config:
    size: int = 12
    obstacle_density: float = 0.20
    max_steps: int = 100
    switch_step: int = 12
    position_noise_prob: float = 0.30
    obstacle_flip_prob: float = 0.04
    visibility_radius: int = 2
    def __post_init__(self):
        if self.size < 6 or not 0 <= self.obstacle_density < 0.6:
            raise ValueError('Use size >= 6 and obstacle density in [0, 0.6).')
        if self.max_steps <= self.switch_step or self.switch_step < 1:
            raise ValueError('Require 1 <= switch_step < max_steps.')
        if not (0 <= self.position_noise_prob <= 1 and 0 <= self.obstacle_flip_prob <= 1):
            raise ValueError('Noise probabilities must be between 0 and 1.')
        if self.visibility_radius < 0:
            raise ValueError('visibility_radius must be nonnegative.')

def reachable(grid, start):
    seen = {start}; todo = deque([start]); n = grid.shape[0]
    while todo:
        r, c = todo.popleft()
        for dr, dc in ACTIONS[:4]:
            p = (r+dr, c+dc)
            if 0 <= p[0] < n and 0 <= p[1] < n and not grid[p] and p not in seen:
                seen.add(p); todo.append(p)
    return seen

def make_world(seed, cfg):
    rng = np.random.default_rng(seed)
    start = (0, 0); goal = (cfg.size-1, cfg.size-1); new_goal = (0, cfg.size-1)
    for _ in range(1000):
        grid = rng.random((cfg.size, cfg.size)) < cfg.obstacle_density
        for p in (start, goal, new_goal): grid[p] = False
        component = reachable(grid, start)
        if goal in component and new_goal in component:
            return grid, start, goal, new_goal
    raise RuntimeError('Could not generate a connected world; lower obstacle density.')

class NavigationEnv(BaseEnv):
    """Gymnasium-style API; unknown obstacle cells are -1, free=0, blocked=1.

    A collision is an attempted move into an obstacle or beyond the grid. The
    robot stays in place. Goal changes at the start of action switch_step+1.
    In goal_change an early arrival waits for the change, ensuring exposure.
    """
    metadata = {'render_modes': []}
    def __init__(self, scenario='normal', config=Config()):
        if scenario not in SCENARIOS: raise ValueError(f'Unknown scenario: {scenario}')
        self.cfg, self.scenario = config, scenario
        if spaces:
            n=config.size
            self.action_space = spaces.Discrete(5)
            self.observation_space = spaces.Dict({
                'position': spaces.Box(0, n-1, (2,), dtype=np.int32),
                'goal': spaces.Box(0, n-1, (2,), dtype=np.int32),
                'obstacles': spaces.Box(-1, 1, (n,n), dtype=np.int8)})
    def reset(self, *, seed=None, options=None):
        if gym: super().reset(seed=seed)
        if seed is None: seed = int(np.random.SeedSequence().entropy)
        self.seed_value = int(seed)
        self.grid, self.position, self.goal, self.new_goal = make_world(self.seed_value, self.cfg)
        # Independent observation stream ensures identical maps across scenarios.
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed_value, 137]))
        self.steps = self.collisions = 0; self.changed = False; self.done = False
        return self._observation(), {'seed': self.seed_value}
    def _observation(self):
        pos = self.position; view = self.grid.astype(np.int8).copy(); n=self.cfg.size
        if self.scenario == 'noise':
            if self.rng.random() < self.cfg.position_noise_prob:
                dr,dc = ACTIONS[int(self.rng.integers(4))]
                pos = (int(np.clip(pos[0]+dr,0,n-1)), int(np.clip(pos[1]+dc,0,n-1)))
            flips = self.rng.random((n,n)) < self.cfg.obstacle_flip_prob
            view[flips] = 1 - view[flips]
        elif self.scenario == 'partial':
            rr,cc=np.indices((n,n))
            view[np.abs(rr-self.position[0])+np.abs(cc-self.position[1]) > self.cfg.visibility_radius] = -1
        view[pos] = 0
        return {'position': np.array(pos,dtype=np.int32), 'goal': np.array(self.goal,dtype=np.int32), 'obstacles': view}
    def step(self, action):
        if self.done: raise RuntimeError('Episode finished: reset before stepping.')
        if not isinstance(action, (int,np.integer)) or not 0 <= int(action) < 5: raise ValueError('Invalid action')
        dr,dc=ACTIONS[int(action)]; p=(self.position[0]+dr,self.position[1]+dc)
        blocked=not (0 <= p[0] < self.cfg.size and 0 <= p[1] < self.cfg.size) or self.grid[p]
        if blocked: self.collisions += 1
        else: self.position=p
        self.steps += 1
        if self.scenario == 'goal_change' and not self.changed and self.steps == self.cfg.switch_step:
            self.goal = self.new_goal; self.changed = True
        success = self.position == self.goal and (self.scenario != 'goal_change' or self.changed)
        terminated=bool(success); truncated=bool(self.steps >= self.cfg.max_steps and not success)
        self.done=terminated or truncated
        info={'success':success,'collision':bool(blocked),'goal_changed':self.changed,
              'steps':self.steps, 'true_position':self.position}
        return self._observation(), (10.0 if success else -1.0 - float(blocked)), terminated, truncated, info

def astar(obs):
    """Plan on the current observation; unknown cells are optimistically free."""
    grid=obs['obstacles']; n=len(grid); start=tuple(obs['position']); goal=tuple(obs['goal'])
    queue=[(0,0,start)]; cost={start:0}; parent={}; count=0
    while queue:
        _,g,p=heapq.heappop(queue)
        if g != cost[p]: continue
        if p == goal:
            if p == start: return 4
            while parent[p][0] != start: p=parent[p][0]
            return parent[p][1]
        for a,(dr,dc) in enumerate(ACTIONS[:4]):
            q=(p[0]+dr,p[1]+dc)
            if 0 <= q[0] < n and 0 <= q[1] < n and grid[q] != 1 and g+1 < cost.get(q,10**9):
                cost[q]=g+1; parent[q]=(p,a); count+=1
                h=abs(q[0]-goal[0])+abs(q[1]-goal[1])
                heapq.heappush(queue,(g+1+h,g+1,q))
    return 4

def greedy(obs):
    """Myopic baseline, choosing the visible move nearest to the current goal."""
    p=tuple(obs['position']); goal=tuple(obs['goal']); grid=obs['obstacles']; n=len(grid)
    candidates=[]
    for a,(dr,dc) in enumerate(ACTIONS[:4]):
        q=(p[0]+dr,p[1]+dc)
        if 0 <= q[0] < n and 0 <= q[1] < n and grid[q] != 1:
            candidates.append((abs(q[0]-goal[0])+abs(q[1]-goal[1]),a))
    return min(candidates)[1] if candidates and p != goal else 4

class MemoryAStar:
    """A* over a persistent map; latest observed cell value replaces old value."""
    def __init__(self):
        self.memory = None
    def __call__(self, obs):
        visible = obs['obstacles']
        if self.memory is None: self.memory = np.full_like(visible, -1)
        known = visible != -1
        self.memory[known] = visible[known]
        merged = dict(obs)
        merged['obstacles'] = self.memory.copy()
        merged['obstacles'][tuple(obs['position'])] = 0
        return astar(merged)

AGENTS={'A* replanning':astar, 'A* with memory':MemoryAStar, 'Greedy':greedy}

def run_episode(seed, scenario, agent, config=Config(), keep_trace=False):
    env=NavigationEnv(scenario,config); obs,_=env.reset(seed=seed)
    if isinstance(agent, type): agent = agent()  # Fresh memory for every episode.
    trace=[env.position]; goals=[env.goal]
    for _ in range(config.max_steps):
        obs,_,term,trunc,info=env.step(int(agent(obs)))
        trace.append(env.position); goals.append(env.goal)
        if term or trunc: break
    row={'seed':seed,'scenario':scenario,'success':int(info['success']),
         'collisions':env.collisions,'steps':env.steps,
         'recovery_steps':env.steps-config.switch_step if scenario == 'goal_change' and info['success'] else np.nan,
         'goal_changed':int(env.changed)}
    return (row,env,trace,goals) if keep_trace else row
