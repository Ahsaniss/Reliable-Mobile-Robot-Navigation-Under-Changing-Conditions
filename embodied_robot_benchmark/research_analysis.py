"""Matched-map bootstrap comparisons and held-out corruption sensitivity analysis."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from robot_benchmark import Config, Reactive, VectorField, QAgent, episode

def paired_analysis(episodes, output='results', bootstrap_samples=5000, bootstrap_seed=2026, reference='Reactive'):
    """Bootstrap test maps, keeping each controller's outcome paired by map seed."""
    if bootstrap_samples < 100: raise ValueError('Need at least 100 bootstrap samples')
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(bootstrap_seed); rows=[]
    for scenario in episodes.scenario.unique():
        subset=episodes[episodes.scenario==scenario]
        base=subset[subset.agent==reference][['seed','success']].rename(columns={'success':'reference'})
        if base.seed.duplicated().any(): raise ValueError('Duplicate reference map seed')
        for agent in sorted(a for a in subset.agent.unique() if a!=reference):
            treatment=subset[subset.agent==agent][['seed','success']].rename(columns={'success':'candidate'})
            if treatment.seed.duplicated().any(): raise ValueError('Duplicate candidate map seed')
            paired=base.merge(treatment,on='seed',how='inner',validate='one_to_one')
            if len(paired)!=len(base) or len(paired)!=len(treatment): raise ValueError('Unmatched evaluation seeds')
            diff=(paired.candidate-paired.reference).to_numpy(); n=len(diff)
            samples=diff[rng.integers(0,n,size=(bootstrap_samples,n))].mean(axis=1)
            lo,hi=np.percentile(samples,[2.5,97.5]); rows.append({'scenario':scenario,'agent':agent,'reference':reference,'paired_maps':n,'success_difference_pp':100*diff.mean(),'bootstrap_ci_low_pp':100*lo,'bootstrap_ci_high_pp':100*hi,'bootstrap_samples':bootstrap_samples,'bootstrap_seed':bootstrap_seed})
    result=pd.DataFrame(rows); result.to_csv(out/('paired_comparisons.csv' if reference=='Reactive' else 'paired_vs_vector_field.csv'),index=False)
    return result

def severity_sweep(qs,output='results',n_eval=50,seed_start=1000):
    """Use a disjoint map set and alter one corruption parameter at a time."""
    if n_eval<1 or seed_start<0 or seed_start+n_eval>100000: raise ValueError('Invalid or training-overlapping seeds')
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    agents={'Reactive':Reactive(),'Vector field':VectorField(),**{f'Q-learning seed {i}':QAgent(q) for i,q in enumerate(qs)}}
    levels={'noise':[0.,.08,.16,.32], 'dropout':[0.,.1,.25,.4]}; rows=[]
    for condition,values in levels.items():
        for value in values:
            cfg=replace(Config(),**({'sensor_noise':value} if condition=='noise' else {'drop_probability':value}))
            for name,agent in agents.items():
                for seed in range(seed_start,seed_start+n_eval):
                    row=episode(agent,condition,seed,cfg); row.update(agent=name,severity=value); rows.append(row)
    df=pd.DataFrame(rows); df.to_csv(out/'severity_episodes.csv',index=False)
    summary=df.groupby(['scenario','severity','agent'],as_index=False).agg(episodes=('success','size'),success_rate=('success','mean'),mean_collisions=('collisions','mean'))
    summary.to_csv(out/'severity_summary.csv',index=False)
    (out/'severity_settings.json').write_text(json.dumps({'map_seeds':list(range(seed_start,seed_start+n_eval)),'noise_standard_deviations':levels['noise'],'dropout_probabilities':levels['dropout'],'comment':'Matched map seeds across controllers and levels; disjoint from default primary evaluation and training seeds.'},indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for ax,condition in zip(axes,['noise','dropout']):
        for name in agents:
            s=summary[(summary.scenario==condition)&(summary.agent==name)]
            ax.plot(s.severity,100*s.success_rate,marker='o',label=name)
        ax.set(xlabel='Noise standard deviation (units)' if condition=='noise' else 'Per-ray dropout probability',ylabel='Success rate (%)',ylim=(-3,103),title='Range noise' if condition=='noise' else 'Sensor dropout');ax.grid(alpha=.25)
    axes[1].legend(fontsize=7,loc='lower left');fig.suptitle(f'Sensitivity on {n_eval} held-out maps per point');fig.savefig(out/'severity_sweep.png',dpi=170);plt.close(fig)
    return df,summary
