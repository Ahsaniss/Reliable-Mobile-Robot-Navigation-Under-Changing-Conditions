"""Run the benchmark and save auditable results and plots."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from navigation import Config, AGENTS, SCENARIOS, run_episode

def run_benchmark(n_episodes=100, seed_start=0, output_dir='results', config=Config()):
    if n_episodes < 1: raise ValueError('n_episodes must be positive')
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    records=[]
    for name,agent in AGENTS.items():
        for scenario in SCENARIOS:
            for seed in range(seed_start,seed_start+n_episodes):
                row=run_episode(seed,scenario,agent,config); row['agent']=name; records.append(row)
    df=pd.DataFrame(records); df.to_csv(out/'episodes.csv',index=False)
    summary=(df.groupby(['agent','scenario'],sort=False).agg(
        episodes=('success','size'), success_rate=('success','mean'),
        mean_collisions=('collisions','mean'), mean_steps_all=('steps','mean'),
        mean_recovery_steps_successes=('recovery_steps','mean')).reset_index())
    success_steps=(df[df.success==1].groupby(['agent','scenario'])['steps'].mean().rename('mean_steps_successes').reset_index())
    summary=summary.merge(success_steps,on=['agent','scenario'],how='left')
    base=summary[summary.scenario=='normal'][['agent','success_rate']].rename(columns={'success_rate':'normal_success_rate'})
    summary=summary.merge(base,on='agent'); summary['success_change_pp']=100*(summary.success_rate-summary.normal_success_rate)
    # Wilson intervals are descriptive marginal 95% intervals across map seeds.
    z=1.96; p=summary.success_rate; n=summary.episodes
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    summary['success_ci_low']=np.maximum(0,center-half)
    summary['success_ci_high']=np.minimum(1,center+half)
    summary.to_csv(out/'summary.csv',index=False)
    (out/'settings.json').write_text(json.dumps({'config':asdict(config),'episodes_per_agent_scenario':n_episodes,'seed_start':seed_start,'seeds':list(range(seed_start,seed_start+n_episodes)), 'agents':list(AGENTS),'scenarios':list(SCENARIOS)},indent=2))
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    x=np.arange(len(SCENARIOS)); width=.8/len(AGENTS)
    for i,name in enumerate(AGENTS):
        s=summary[summary.agent==name].set_index('scenario').reindex(SCENARIOS)
        axes[0].bar(x+(i-(len(AGENTS)-1)/2)*width,100*s.success_rate,width,label=name, yerr=[100*np.maximum(0,s.success_rate-s.success_ci_low),100*np.maximum(0,s.success_ci_high-s.success_rate)], capsize=2)
        axes[1].bar(x+(i-(len(AGENTS)-1)/2)*width,s.mean_collisions,width,label=name)
    for ax in axes:
        ax.set_xticks(x,['Normal','Noise','Partial','Goal change'],rotation=15); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    axes[0].set(ylabel='Success rate (%)',ylim=(0,105),title='Task success'); axes[1].set(ylabel='Collisions per episode',title='Safety proxy'); axes[0].legend()
    fig.suptitle(f'Navigation benchmark • {n_episodes} paired map seeds per condition'); fig.savefig(out/'benchmark_results.png',dpi=170); plt.close(fig)
    row,env,trace,goals=run_episode(seed_start,'goal_change',AGENTS['A* replanning'],config,True)
    fig,ax=plt.subplots(figsize=(6,6)); ax.imshow(env.grid,cmap='Greys',vmin=0,vmax=1,origin='upper')
    t=np.array(trace); ax.plot(t[:,1],t[:,0],'-',color='#149ddd',lw=2,label='Robot path')
    ax.scatter([trace[0][1]],[trace[0][0]],s=100,c='#19a35b',marker='o',label='Start',zorder=3)
    initial=goals[0]; final=goals[-1]
    ax.scatter([initial[1]],[initial[0]],s=150,c='#f59e0b',marker='*',label='Initial goal',zorder=3)
    ax.scatter([final[1]],[final[0]],s=150,c='#e33b3b',marker='*',label='Changed goal',zorder=3)
    ax.set_xticks(range(config.size)); ax.set_yticks(range(config.size)); ax.grid(color='lightgrey',alpha=.3); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=2); ax.set_title(f'Example goal-change episode (seed {seed_start})'); fig.tight_layout(); fig.savefig(out/'environment_example.png',dpi=170,bbox_inches='tight'); plt.close(fig)
    return df,summary

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--episodes',type=int,default=100); parser.add_argument('--seed-start',type=int,default=0); parser.add_argument('--output-dir',default='results'); args=parser.parse_args()
    _,summary=run_benchmark(args.episodes,args.seed_start,args.output_dir); print(summary.to_string(index=False))


def run_visibility_sweep(n_episodes=100, seed_start=0, output_dir='results', radii=(1,2,3,4)):
    """Vary just visibility radius on matched maps for both planners."""
    from dataclasses import replace
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for radius in radii:
        config=replace(Config(),visibility_radius=int(radius))
        for name in ('A* replanning','A* with memory'):
            for seed in range(seed_start,seed_start+n_episodes):
                row=run_episode(seed,'partial',AGENTS[name],config)
                row.update(agent=name,visibility_radius=radius); rows.append(row)
    data=pd.DataFrame(rows); data.to_csv(out/'visibility_sweep_episodes.csv',index=False)
    result=data.groupby(['agent','visibility_radius'],as_index=False).agg(episodes=('success','size'),success_rate=('success','mean'),mean_collisions=('collisions','mean'))
    z=1.96; p=result.success_rate; n=result.episodes
    c=(p+z*z/(2*n))/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    result['success_ci_low']=np.maximum(0,c-h); result['success_ci_high']=np.minimum(1,c+h)
    result.to_csv(out/'visibility_sweep_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for name in ('A* replanning','A* with memory'):
        s=result[result.agent==name]
        ax.errorbar(s.visibility_radius,100*s.success_rate,yerr=[100*np.maximum(0,s.success_rate-s.success_ci_low),100*np.maximum(0,s.success_ci_high-s.success_rate)],marker='o',capsize=4,label=name)
    ax.set(xlabel='Visibility radius (grid cells, Manhattan distance)',ylabel='Success rate (%)',ylim=(-2,105),title='Does map memory improve limited-visibility navigation?')
    ax.set_xticks(list(radii)); ax.grid(alpha=.25); ax.legend(); fig.savefig(out/'visibility_sweep.png',dpi=170); plt.close(fig)
    return data,result
