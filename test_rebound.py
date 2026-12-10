import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch
from engine import analyze, rebound_box, indicators, market_context, backtest

class ReboundTests(unittest.TestCase):
    def setUp(self):
        x=np.arange(240); c=100+4*np.sin(x*np.pi/5)
        self.d=pd.DataFrame(dict(Open=c-.3,High=c+1,Low=c-1,Close=c,Volume=1e6),index=pd.bdate_range('2025-01-01',periods=len(c)))
    def box(self,d): return rebound_box(d,40,True,indicators(d))
    def bar(self,d,i,o,h,l,c,v=1e6): d.iloc[i]=[o,h,l,c,v]
    def test_frozen_fit(self):
        a=self.box(self.d); d=self.d.copy()
        self.bar(d,-3,94,95,85,90); self.bar(d,-2,90,91,85,89); self.bar(d,-1,89,98,86,97)
        b=self.box(d)
        self.assertEqual(a['fit_date'],str(d.index[-4].date()))
        for k in ['lower','upper','stop','target']: self.assertAlmostEqual(a[k],b[k])
        self.assertTrue(b['support_broken']); self.assertEqual(b['status'],'下限割れ警戒')
    def test_confirmed_rebound(self):
        b=self.box(self.d)
        self.assertTrue(b['valid']); self.assertTrue(b['touched']); self.assertTrue(b['confirmed']); self.assertEqual(b['timing_priority'],4)
    def test_early_rebound(self):
        d=self.d.copy(); self.bar(d,-2,96.8,98,95.4,96.0,500000); self.bar(d,-1,96.0,97.5,95.8,97.4,1300000)
        b=self.box(d); self.assertFalse(b['confirmed']); self.assertEqual(b['status'],'下限反発兆候')
    def test_upper_not_candidate(self):
        d=self.d.copy(); self.bar(d,-1,102.8,104.7,102.2,104.2); b=self.box(d)
        self.assertEqual(b['timing_priority'],0); self.assertEqual(b['status'],'上限接近・利益余地小')
    def test_market_range_and_falling(self):
        self.assertTrue(market_context(self.d)[1]); d=self.d.copy(); d[['Open','High','Low','Close']]*=np.linspace(1,.65,len(d))[:,None]
        self.assertFalse(market_context(d)[1]); self.assertIn('第4',market_context(d)[0])
    def test_stage3_candidate(self):
        d=self.d.copy(); d[['Open','High','Low','Close']]*=np.r_[np.linspace(.45,1,200),np.ones(40)][:,None]
        label,ok=market_context(d); self.assertTrue(ok); self.assertIn('第3候補',label)
    def test_market_gate(self):
        for range_only in [True,False]:
            with patch('engine.market_context',return_value=('第4候補・下降警戒',False)):
                a,_=analyze(self.d,self.d,self.d,range_only=range_only)
                self.assertFalse(a['signal']); self.assertFalse(a['regime_ok'])
        with patch('engine.market_context',return_value=('第2候補・上昇',False)):
            self.assertFalse(analyze(self.d,self.d,self.d,range_only=True)[0]['regime_ok'])
            self.assertTrue(analyze(self.d,self.d,self.d,range_only=False)[0]['regime_ok'])
    def test_backtest_entry_exit_and_liquidity(self):
        d=self.d.copy(); sigday=d.index[-4]; entryday=d.index[-3]; self.bar(d,-3,100,106,96,104)
        def signal(data,*args,**kwargs):
            return dict(signal=data.index[-1]==sigday,date=str(data.index[-1].date()),stop=95.,target=110.),[]
        with patch('engine.analyze',side_effect=signal):
            trades,_=backtest(d,d,d,sigday,d.index[-1],hold=1,liquidity=0)
            self.assertEqual(len(trades),1); self.assertEqual(trades.iloc[0].entry_date,entryday)
            self.assertEqual(trades.iloc[0].entry,100.); self.assertEqual(trades.iloc[0]['exit'],104.)
            trades,_=backtest(d,d,d,sigday,d.index[-1],hold=1,liquidity=1e20)
            self.assertTrue(trades.empty)
    def test_no_future_indicator_leak(self):
        date=self.d.index[-5]; prefix=self.d.loc[:date]; a,_=analyze(prefix,prefix,prefix,ind=indicators(self.d).loc[:date]); b,_=analyze(prefix,prefix,prefix)
        for k in ['lower','upper','position','cmf','obv3','status','signal']: self.assertEqual(a[k],b[k])

if __name__=='__main__': unittest.main()
