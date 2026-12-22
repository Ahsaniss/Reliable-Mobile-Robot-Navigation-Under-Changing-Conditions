import tempfile, unittest
import numpy as np
import pandas as pd
from research_analysis import paired_analysis
class AnalysisTests(unittest.TestCase):
    def test_paired_difference_and_repeatability(self):
        df=pd.DataFrame({'agent':['Reactive']*3+['Q-learning seed 0']*3,'scenario':['normal']*6,'seed':[0,1,2,0,1,2],'success':[0,1,0,1,1,0]})
        with tempfile.TemporaryDirectory() as d:
            a=paired_analysis(df,d,100,7);b=paired_analysis(df,d,100,7)
        self.assertAlmostEqual(a.success_difference_pp.iloc[0],100/3);pd.testing.assert_frame_equal(a,b)
    def test_reject_unmatched_maps(self):
        df=pd.DataFrame({'agent':['Reactive','Q-learning seed 0'],'scenario':['normal']*2,'seed':[0,1],'success':[0,1]})
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): paired_analysis(df,d,100,7)
if __name__=='__main__':unittest.main()
