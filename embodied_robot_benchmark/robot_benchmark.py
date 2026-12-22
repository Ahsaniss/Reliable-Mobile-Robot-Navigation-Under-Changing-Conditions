"""Continuous differential-drive-inspired mobile robot with ray-based range sensing."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

@dataclass(frozen=True)
class Config:
    world_size: float = 10.0
    robot_radius: float = .18
    obstacle_radius: float = .42
    n_obstacles: int = 8
    sensor_range: float = 3.0
    sensor_noise: float = .12
    drop_probability: float = .22
    move_step: float = .22
    turn_step: float = .36
    goal_radius: float = .38
    max_steps: int = 120
    switch_step: int = 45

ACTIONS = (-1,0,1)  # turn left, straight, turn right; then move forward
ANGLES=np.linspace(-np.pi/2,np.pi/2,7)
SCENARIOS=('normal','noise','dropout','goal_change')

def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi

def make_world(seed,cfg):
    rng=np.random.default_rng(seed); start=np.array([1.,1.]); goals=[np.array([9.,9.]),np.array([1.,9.])]; obs=[]
    for _ in range(1000):
        p=rng.uniform(1,9,2)
        if min(np.linalg.norm(p-q) for q in [start]+goals+obs)>1.05:
            obs.append(p)
            if len(obs)==cfg.n_obstacles: break
    if len(obs)!=cfg.n_obstacles: raise ValueError('Could not place obstacles')
    return np.array(obs),start,goals

class RobotEnv:
    """Planar robot; circle obstacles, differential-drive-like turn then move.
    Collision blocks motion but does not end the episode. Sensor readings are
    seven ideal radial distances including world boundaries, with corruptions.
    """
    def __init__(self,scenario='normal',cfg=Config()):
        if scenario not in SCENARIOS: raise ValueError('invalid scenario')
        self.scenario=scenario; self.cfg=cfg
    def reset(self,seed):
        self.obstacles,self.pos,self.goals=make_world(int(seed),self.cfg)
        self.rng=np.random.default_rng(np.random.SeedSequence([int(seed),731]))
        self.heading=np.pi/4; self.goal=self.goals[0].copy(); self.steps=0; self.collisions=0; self.changed=False; self.done=False
        return self.observe()
    def sense(self):
        c=self.cfg; angles=self.heading+ANGLES
        dirs=np.column_stack((np.cos(angles),np.sin(angles)))
        rel=self.obstacles-self.pos
        proj=dirs@rel.T
        disc=proj**2-(np.sum(rel**2,axis=1)[None,:]-c.obstacle_radius**2)
        hit=np.where((disc>=0)&(proj>0),proj-np.sqrt(np.maximum(disc,0)),np.inf)
        hit=np.where(hit>=0,hit,np.inf)
        dist=np.minimum(np.min(hit,axis=1),c.sensor_range)
        with np.errstate(divide='ignore',invalid='ignore'):
            tx=np.where(dirs[:,0]>0,(c.world_size-self.pos[0])/dirs[:,0],-self.pos[0]/dirs[:,0])
            ty=np.where(dirs[:,1]>0,(c.world_size-self.pos[1])/dirs[:,1],-self.pos[1]/dirs[:,1])
        dist=np.minimum(dist,np.minimum(tx,ty)); dist=np.clip(dist,0,c.sensor_range)
        if self.scenario=='noise': dist=np.clip(dist+self.rng.normal(0,c.sensor_noise,len(dist)),0,c.sensor_range)
        if self.scenario=='dropout': dist=np.where(self.rng.random(len(dist))<c.drop_probability,c.sensor_range,dist)
        return dist
    def observe(self):
        delta=self.goal-self.pos; bearing=wrap(math.atan2(delta[1],delta[0])-self.heading)
        return {'ranges':self.sense(), 'bearing':bearing, 'distance':float(np.linalg.norm(delta))}
    def step(self,action):
        if self.done: raise RuntimeError('reset required')
        c=self.cfg; old_dist=np.linalg.norm(self.goal-self.pos)
        self.heading=wrap(self.heading+ACTIONS[int(action)]*c.turn_step)
        new=self.pos+c.move_step*np.array([np.cos(self.heading),np.sin(self.heading)])
        collision=bool(np.any(new<c.robot_radius) or np.any(new>c.world_size-c.robot_radius) or np.any(np.linalg.norm(self.obstacles-new,axis=1)<c.robot_radius+c.obstacle_radius))
        if collision: self.collisions+=1
        else: self.pos=new
        progress=old_dist-np.linalg.norm(self.goal-self.pos)
        self.steps+=1
        if self.scenario=='goal_change' and self.steps==c.switch_step: self.goal=self.goals[1].copy(); self.changed=True
        success=bool(np.linalg.norm(self.goal-self.pos)<=c.goal_radius and (self.scenario!='goal_change' or self.changed))
        self.done=success or self.steps>=c.max_steps
        reward=3*progress-.02-(1.0 if collision else 0)+(10 if success else 0)
        return self.observe(),float(reward),self.done,{'success':success,'collision':collision}

class Reactive:
    def act(self,obs):
        r=obs['ranges']; b=obs['bearing']
        if r[3]<.8:
            return 0 if np.mean(r[:3])>np.mean(r[4:]) else 2
        return 2 if b>.22 else 0 if b<-.22 else 1

class VectorField:
    """Local obstacle repulsion plus goal attraction; no map or privileged state."""
    def act(self, obs):
        ranges=obs['ranges']; bearing=obs['bearing']
        desired=np.array([np.cos(bearing),np.sin(bearing)])
        # Sensor angles are robot-relative. A narrow safety radius increases
        # repulsion before contact; side rays help turn around obstacles.
        influence=1.35
        weights=np.maximum(0.0, (influence-ranges)/influence)**2
        ray_vectors=np.column_stack((np.cos(ANGLES),np.sin(ANGLES)))
        desired=desired-2.2*(weights[:,None]*ray_vectors).sum(axis=0)
        angle=np.arctan2(desired[1],desired[0])
        return 2 if angle>.16 else 0 if angle<-.16 else 1

# Relative angle convention: positive action is counterclockwise (left).
# Sensor index 0 points right and index 6 points left.
def state(obs):
    b=obs['bearing']; bearing=0 if b<-.3 else 2 if b>.3 else 1
    r=obs['ranges']; front=int(r[3]<.9); right=int(np.min(r[:3])<.7); left=int(np.min(r[4:])<.7)
    return (bearing,front,right,left)

class QAgent:
    def __init__(self,q): self.q=q
    def act(self,obs): return int(np.argmax(self.q[state(obs)]))

def train(seed=0,episodes=2500,cfg=Config()):
    rng=np.random.default_rng(seed); q=np.zeros((3,2,2,2,3)); returns=[]
    # Maps 100000+ are strictly separate from all default evaluation maps.
    for ep in range(episodes):
        env=RobotEnv('normal',cfg); obs=env.reset(100000+seed*10000+ep); total=0
        epsilon=max(.05, .9*(1-ep/episodes)); alpha=.15
        for _ in range(cfg.max_steps):
            st=state(obs); action=int(rng.integers(3)) if rng.random()<epsilon else int(np.argmax(q[st]))
            nxt,reward,done,_=env.step(action); target=reward+(0 if done else .97*np.max(q[state(nxt)]))
            q[st+(action,)]+=alpha*(target-q[st+(action,)]); total+=reward; obs=nxt
            if done: break
        returns.append(total)
    return q,returns

def episode(agent,scenario,seed,cfg=Config(),trace=False):
    env=RobotEnv(scenario,cfg); obs=env.reset(seed); path=[env.pos.copy()]
    for _ in range(cfg.max_steps):
        obs,_,done,info=env.step(agent.act(obs)); path.append(env.pos.copy())
        if done: break
    result={'seed':seed,'scenario':scenario,'success':int(info['success']),'collisions':env.collisions,'steps':env.steps,
            'recovery_steps':env.steps-cfg.switch_step if scenario=='goal_change' and info['success'] else np.nan}
    return (result,env,np.array(path)) if trace else result

def wilson(p,n):
    z=1.96; center=(p+z*z/(2*n))/(1+z*z/n); half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return np.clip(center-half,0,1),np.clip(center+half,0,1)

def evaluate(qs,output='results',n_eval=50,seed_start=0,cfg=Config()):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);rows=[]
    agents={'Reactive':Reactive(),'Vector field':VectorField(),**{f'Q-learning seed {i}':QAgent(q) for i,q in enumerate(qs)}}
    for name,agent in agents.items():
        for scenario in SCENARIOS:
            for seed in range(seed_start,seed_start+n_eval):
                row=episode(agent,scenario,seed,cfg);row['agent']=name;rows.append(row)
    df=pd.DataFrame(rows); df.to_csv(out/'episodes.csv',index=False)
    summary=df.groupby(['agent','scenario'],as_index=False).agg(episodes=('success','size'),success_rate=('success','mean'),mean_collisions=('collisions','mean'),mean_steps=('steps','mean'),mean_recovery_successes=('recovery_steps','mean'))
    summary['success_ci_low'],summary['success_ci_high']=wilson(summary.success_rate,summary.episodes)
    summary.to_csv(out/'summary.csv',index=False)
    meta={'config':asdict(cfg),'evaluation_seeds':list(range(seed_start,seed_start+n_eval)), 'training_map_seed_rule':'100000 + training_seed*10000 + episode','training_agent_seeds':list(range(len(qs))), 'conditions':list(SCENARIOS)}
    (out/'settings.json').write_text(json.dumps(meta,indent=2))
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained'); x=np.arange(len(SCENARIOS)); w=.8/len(agents)
    for i,name in enumerate(agents):
        s=summary[summary.agent==name].set_index('scenario').reindex(SCENARIOS); low=np.maximum(0,s.success_rate-s.success_ci_low); high=np.maximum(0,s.success_ci_high-s.success_rate)
        ax.bar(x+(i-(len(agents)-1)/2)*w,100*s.success_rate,w,label=name,yerr=[100*low,100*high],capsize=2)
    ax.set_xticks(x,['Normal','Range noise','Sensor dropout','Goal change']);ax.set(ylabel='Success rate (%)',ylim=(0,105),title='Mobile-robot evaluation (95% Wilson intervals)');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.savefig(out/'results.png',dpi=170);plt.close(fig)
    _,env,path=episode(Reactive(),'goal_change',seed_start,cfg,True)
    fig,ax=plt.subplots(figsize=(6,6),layout='constrained');
    for o in env.obstacles: ax.add_patch(plt.Circle(o,cfg.obstacle_radius,color='#334155'))
    ax.plot(path[:,0],path[:,1],color='#0284c7',label='Robot trajectory');ax.scatter([1],[1],c='green',s=70,label='Start');ax.scatter([9,1],[9,9],c=['orange','red'],marker='*',s=150,label='Initial / changed goal');ax.set(xlim=(0,10),ylim=(0,10),aspect='equal',title='Goal-change episode: reactive controller',xlabel='x (simulation units)',ylabel='y (simulation units)');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.savefig(out/'robot_example.png',dpi=170);plt.close(fig)
    return df,summary
