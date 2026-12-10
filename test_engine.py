import unittest
import numpy as np
import pandas as pd
from engine import box, analyze, backtest, clean, weekly, indicators

class Tests(unittest.TestCase):
    def setUp(self):
        x=np.arange(240); c=100+4*np.sin(x*np.pi/5); self.d=pd.DataFrame(dict(Open=c-.3,High=c+1,Low=c-1,Close=c,Volume=1000000),index=pd.bdate_range('2025-01-01',periods=len(x)))
        self.m=self.d.copy(); self.m[['Open','High','Low','Close']]*=np.linspace(1,.75,len(x))[:,None]
    def test_clean(self):
        self.assertEqual(len(clean(self.d)),len(self.d))
    def test_box(self):
        a=box(self.d,40); self.assertTrue(a['valid']); self.assertEqual(a['kind'],'水平型')
        changed=self.d.copy(); changed.iloc[-1,3]=200; b=box(changed,40)
        self.assertEqual(a['lower'],b['lower']); self.assertEqual(a['upper'],b['upper']); self.assertGreater(b['position'],100)
    def test_downtrend(self):
        d=self.d.copy(); d[['Open','High','Low','Close']]*=np.linspace(1,.3,len(d))[:,None]; a=box(d,40); self.assertFalse(a['valid'])
    def test_week(self):
        d=self.d.loc[:'2025-11-05']; self.assertLess(weekly(d).index[-1],d.index[-1])
    def test_full(self):
        a,b=analyze(self.d,self.m,self.m); self.assertEqual(len(b),10); self.assertGreater(a['rs63'],0)
        q,p=backtest(self.d,self.m,self.m,self.d.index[-40],self.d.index[-1]); self.assertIsInstance(q,pd.DataFrame)
        if not q.empty: self.assertTrue((pd.to_datetime(q.signal_date)<q.entry_date).all())
    def test_missing(self):
        with self.assertRaises(ValueError): analyze(self.d.drop(self.d.index[-2]),self.m,self.m,sessions=self.d.index)
if __name__=='__main__': unittest.main()
