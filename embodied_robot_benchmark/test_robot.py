import unittest
import numpy as np
from robot_benchmark import RobotEnv,Config,Reactive,train,make_world,episode,state
class Tests(unittest.TestCase):
    def test_seed_and_scenario_matching(self):
        worlds=[make_world(3,Config())[0] for _ in range(2)];self.assertTrue(np.array_equal(*worlds))
        a=RobotEnv('normal');b=RobotEnv('noise');a.reset(3);b.reset(3);self.assertTrue(np.array_equal(a.obstacles,b.obstacles))
    def test_sensor_ranges_and_collision(self):
        e=RobotEnv();o=e.reset(1);self.assertTrue(np.all((o['ranges']>=0)&(o['ranges']<=e.cfg.sensor_range)))
        e.pos=np.array([.19,5.]);e.heading=np.pi;e.step(1);self.assertEqual(e.collisions,1);self.assertTrue(np.allclose(e.pos,[.19,5.]))
    def test_goal_switch(self):
        e=RobotEnv('goal_change');e.reset(0)
        for _ in range(e.cfg.switch_step): o,r,done,info=e.step(1)
        self.assertTrue(e.changed);self.assertTrue(np.array_equal(e.goal,e.goals[1]));self.assertFalse(done)
    def test_training_determinism(self):
        a,_=train(0,2);b,_=train(0,2);self.assertTrue(np.array_equal(a,b))
    def test_repeatable(self): self.assertEqual(episode(Reactive(),'noise',42),episode(Reactive(),'noise',42))
if __name__=='__main__': unittest.main()
