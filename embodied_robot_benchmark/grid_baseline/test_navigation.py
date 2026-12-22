import unittest
import numpy as np
from navigation import Config, NavigationEnv, AGENTS, run_episode, make_world, reachable, MemoryAStar

class BenchmarkTests(unittest.TestCase):
    def test_world_reproducible_and_goals_reachable(self):
        cfg=Config()
        for seed in range(20):
            grid,start,goal,new=make_world(seed,cfg)
            self.assertTrue(np.array_equal(grid,make_world(seed,cfg)[0]))
            self.assertIn(goal,reachable(grid,start)); self.assertIn(new,reachable(grid,start))
    def test_normal_astar_succeeds_without_collisions(self):
        for seed in range(20):
            row=run_episode(seed,'normal',AGENTS['A* replanning'])
            self.assertEqual(row['success'],1); self.assertEqual(row['collisions'],0)
    def test_collision_and_timeout(self):
        env=NavigationEnv(); env.reset(seed=1)
        pos=env.position
        _,_,term,trunc,info=env.step(0)
        self.assertEqual(env.position,pos); self.assertTrue(info['collision'])
        while not (term or trunc): _,_,term,trunc,info=env.step(4)
        self.assertTrue(trunc); self.assertEqual(env.steps,env.cfg.max_steps)
    def test_goal_change_visible_at_exact_step(self):
        cfg=Config(); env=NavigationEnv('goal_change',cfg); obs,_=env.reset(seed=0)
        old=tuple(obs['goal'])
        for i in range(cfg.switch_step):
            obs,_,term,trunc,info=env.step(4)
            if i < cfg.switch_step-1: self.assertEqual(tuple(obs['goal']),old)
        self.assertEqual(tuple(obs['goal']),env.new_goal); self.assertTrue(info['goal_changed'])
    def test_conditions_same_map_and_partial_mask(self):
        envs=[NavigationEnv(s) for s in ['normal','noise','partial','goal_change']]
        observations=[e.reset(seed=12)[0] for e in envs]
        for e in envs[1:]: self.assertTrue(np.array_equal(e.grid,envs[0].grid))
        self.assertTrue(np.any(observations[2]['obstacles']==-1))
    def test_memory_retains_and_updates_observations(self):
        agent=MemoryAStar()
        obs={'position':np.array([0,0]),'goal':np.array([2,2]),'obstacles':np.array([[0,1,-1],[-1,-1,-1],[-1,-1,-1]],dtype=np.int8)}
        agent(obs)
        obs['obstacles'][:]=-1; obs['obstacles'][0,0]=0
        agent(obs); self.assertEqual(agent.memory[0,1],1)
        obs['obstacles'][0,1]=0; agent(obs); self.assertEqual(agent.memory[0,1],0)
        self.assertIsNone(MemoryAStar().memory)
    def test_repeatable_episode(self):
        self.assertEqual(run_episode(42,'noise',AGENTS['A* replanning']),run_episode(42,'noise',AGENTS['A* replanning']))
if __name__=='__main__': unittest.main()
