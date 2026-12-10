import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch
import unified_core as u

class TestRouter(unittest.TestCase):
    def test_standard_stage2(self):
        for aux in (False,True):self.assertEqual(u.route(2,True,1,False,True,aux)[0],u.STAGE)
    def test_stage3_opt_in(self):
        self.assertEqual(u.route(3,True,1,False,False,False)[0],u.WAIT)
        self.assertEqual(u.route(3,True,1,False,False,True)[0],u.BOX)
    def test_stage4_never(self):
        for aux in (False,True):self.assertEqual(u.route(4,True,1,False,True,aux)[0],u.WAIT)
    def test_stage1_unknown_never(self):
        for n in (0,1):self.assertEqual(u.route(n,True,1,False,True,True)[0],u.WAIT)
    def test_quality_hard_gate(self):
        for stage in (2,3,4):
            for q,c,severe in [(False,1,False),(True,.79,False),(True,1,True)]:self.assertEqual(u.route(stage,q,c,severe,True,True)[0],u.WAIT)
    def test_weak_market_or_box(self):
        self.assertEqual(u.route(2,True,1,False,False,True)[0],u.WAIT)
        self.assertEqual(u.route(3,True,1,False,False,True,False)[0],u.WAIT)
    def setUp(self):
        x=np.arange(360);c=100+4*np.sin(x*np.pi/5);self.d=pd.DataFrame(dict(Open=c-.3,High=c+1,Low=c-1,Close=c,Volume=1e6),index=pd.bdate_range('2024-01-01',periods=len(x)));self.sc=pd.DataFrame(index=self.d.index.union(pd.bdate_range(self.d.index[-1]+pd.Timedelta(days=1),periods=5)));self.day=self.d.index[-1]
    def test_data_gap(self):
        self.assertEqual(u.quality(self.d,self.sc.index,self.day),'')
        self.assertTrue(u.quality(self.d.drop(self.d.index[-3]),self.sc.index,self.day))
        self.assertTrue(u.quality(self.d.iloc[:-1],self.sc.index,self.day))
    def test_data_jump(self):
        z=self.d.copy();z.loc[z.index[-1],['Open','High','Low','Close']]*=2;self.assertTrue(u.quality(z,self.sc.index,self.day))
    def test_incomplete_week_not_used(self):
        day=self.d.index[-3];x,w,sh=u.features(self.d,self.d,self.d,self.sc,day);self.assertLess(w.index[-1],day);self.assertEqual(x.index[-1],day)
    def test_future_no_influence(self):
        day=self.d.index[-9];a=u.features(self.d,self.d,self.d,self.sc,day)[2];b=u.features(self.d.loc[:day],self.d.loc[:day],self.d.loc[:day],self.sc,day)[2];pd.testing.assert_frame_equal(a,b)
    def test_structural_selection_not_timing(self):
        a=u.structural_box(self.d);z=self.d.copy();z.loc[z.index[-1],['Open','High','Low','Close']]*=1.03;b=u.structural_box(z)
        for k in ['window','model','lower','upper','fit_date']:self.assertEqual(a[k],b[k])
    def test_static_stock_no_signal(self):
        r=u.stock_row('X','X','Y',self.d,self.d,self.d,self.sc,self.day,u.WAIT,{})
        self.assertEqual(r['標準候補'],'なし');self.assertEqual(r['補助候補'],'なし')
    def test_missing_market_no_signal(self):
        m,s,i=u.overview({},'SPY',{'X':'x'},self.sc,self.day,True);self.assertEqual(m['現在の探索'],u.WAIT)
    def test_aux_never_standard(self):
        for mode in (u.BOX,u.STAGE):
            r=u.stock_row('X','X','Y',self.d,self.d,self.d,self.sc,self.day,mode,{'標準業種条件':True,'補助業種条件':True})
            self.assertEqual(r['標準候補' if mode==u.BOX else '補助候補'],'なし')

if __name__=='__main__':unittest.main()
