import unittest
import pandas as pd
from price_data import acquire, validate, failure_guidance

class MockYF:
    def __init__(self,d,fail_all=False): self.d=d; self.fail_all=fail_all; self.calls=[]
    def Ticker(self,t):
        parent=self
        class T:
            def history(self,**kw):
                parent.calls.append((t,kw['repair']))
                if parent.fail_all or kw['repair']: raise RuntimeError('repair failure')
                return parent.d
        return T()
    def download(self,tickers,**kw):
        if self.fail_all: return pd.DataFrame()
        if isinstance(tickers,str): return self.d
        return pd.concat({t:self.d for t in tickers if t!='MISSING'},axis=1)

class PriceTests(unittest.TestCase):
    def setUp(self):
        self.sessions=pd.bdate_range('2026-06-01',periods=100); self.d=pd.DataFrame(dict(Open=100.,High=102.,Low=99.,Close=101.,Volume=10000),index=self.sessions)
        self.start=self.sessions[0].date(); self.expected=self.sessions[-1]; self.end=(self.expected+pd.Timedelta(days=1)).date()
    def test_recovery(self):
        yf=MockYF(self.d); data,fail,log=acquire(yf,'1306.T',['1628.T'],['9064.T','MISSING'],self.start,self.end,self.expected,self.sessions)
        self.assertEqual(set(data),{'1306.T','1628.T','9064.T','MISSING'}); self.assertFalse(fail); self.assertEqual(yf.calls[:2],[('1306.T',True),('1306.T',False)])
        self.assertEqual(log[0]['結果'],'失敗'); self.assertEqual(log[1]['結果'],'成功')
    def test_market_all_fail(self):
        data,fail,log=acquire(MockYF(self.d,True),'1306.T',['1628.T'],['9064.T'],self.start,self.end,self.expected,self.sessions)
        self.assertFalse(data); self.assertIn('1306.T',fail); self.assertEqual(len(log),3)
    def test_price_first_columns(self):
        raw=pd.concat({'1306.T':self.d},axis=1).swaplevel(axis=1)
        self.assertEqual(len(validate(raw,'1306.T',self.start,self.end,self.expected,self.sessions)),100)
    def test_stale(self):
        with self.assertRaisesRegex(ValueError,'最新確定日不一致'): validate(self.d.iloc[:-1],'1306.T',self.start,self.end,self.expected,self.sessions,True)
    def test_missing_day(self):
        with self.assertRaisesRegex(ValueError,'欠損'): validate(self.d.drop(self.sessions[-2]),'1306.T',self.start,self.end,self.expected,self.sessions,True)
    def test_unknown_ticker(self):
        with self.assertRaisesRegex(ValueError,'価格列なし'): validate(pd.concat({'OTHER':self.d},axis=1),'1306.T',self.start,self.end,self.expected,self.sessions)
    def test_future_data_cut(self):
        raw=pd.concat([self.d,self.d.iloc[-1:].set_axis([self.expected+pd.Timedelta(days=1)])]); self.assertEqual(validate(raw,'1306.T',self.start,self.end,self.expected,self.sessions,True).index[-1],self.expected)
    def test_rate_limit(self):
        class Limit(MockYF):
            def Ticker(self,t):
                class T:
                    def history(self,**kw): raise RuntimeError('Too Many Requests')
                return T()
        data,fail,log=acquire(Limit(self.d),'1306.T',[],[],self.start,self.end,self.expected,self.sessions)
        self.assertFalse(data); self.assertEqual(len(log),1)

    def test_missing_sklearn_and_stale(self):
        parent=self
        class Missing(MockYF):
            def Ticker(self,t):
                class T:
                    def history(self,**kw):
                        if kw['repair']: raise ModuleNotFoundError("No module named 'sklearn'")
                        return parent.d.iloc[:-1]
                return T()
            def download(self,*a,**kw): return parent.d.iloc[:-1]
        data,fail,log=acquire(Missing(self.d),'1306.T',[],[],self.start,self.end,self.expected,self.sessions)
        self.assertFalse(data)
        self.assertEqual(failure_guidance(log,'1306.T',self.expected,self.sessions),{'sklearn_missing':True,'last_observed':self.sessions[-2].date().isoformat()})
    def test_guidance_no_invented_date(self):
        log=[dict(ticker='OTHER',結果='失敗',詳細='ModuleNotFoundError: sklearn')]
        self.assertEqual(failure_guidance(log,'1306.T',self.expected,self.sessions),{'sklearn_missing':False,'last_observed':None})
    def test_guidance_recovered_latest(self):
        data,fail,log=acquire(MockYF(self.d),'1306.T',[],[],self.start,self.end,self.expected,self.sessions)
        self.assertIn('1306.T',data)
        self.assertIsNone(failure_guidance(log,'1306.T',self.expected,self.sessions)['last_observed'])

if __name__=='__main__': unittest.main()
