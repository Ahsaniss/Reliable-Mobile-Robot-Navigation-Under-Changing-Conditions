import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from robot_benchmark import Config,train,evaluate

def run(train_episodes=600,n_eval=50,output='results',seed_start=0):
    if train_episodes<1 or n_eval<1 or train_episodes>10000: raise ValueError('Require 1–10000 training episodes and positive evaluation count')
    if seed_start<0 or seed_start+n_eval>100000: raise ValueError('Evaluation seeds must be in [0,100000), disjoint from training')
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    qs=[]; histories=[]
    for seed in range(3):
        print(f'Training controller {seed+1}/3 ({train_episodes} episodes)',flush=True)
        q,h=train(seed,train_episodes);qs.append(q);histories.append(h);np.save(out/f'q_seed_{seed}.npy',q)
    df,summary=evaluate(qs,out,n_eval,seed_start)
    meta=json.loads((out/'settings.json').read_text());meta['training_episodes_per_seed']=train_episodes;(out/'settings.json').write_text(json.dumps(meta,indent=2))
    np.save(out/'training_returns.npy',np.array(histories))
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for i,h in enumerate(histories):
        window=min(50,len(h)); smooth=np.convolve(h,np.ones(window)/window,'valid');ax.plot(np.arange(window,len(h)+1),smooth,label=f'Training seed {i}')
    ax.set(xlabel='Training episode',ylabel='Return (rolling mean)',title='Training return; exploratory, not evaluation');ax.legend();ax.grid(alpha=.2);fig.savefig(out/'training_curve.png',dpi=160);plt.close(fig)
    print(summary.to_string(index=False));return df,summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train-episodes',type=int,default=600);p.add_argument('--eval-episodes',type=int,default=50);p.add_argument('--seed-start',type=int,default=0);p.add_argument('--output',default='results');a=p.parse_args();run(a.train_episodes,a.eval_episodes,a.output,a.seed_start)
