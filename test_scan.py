import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scan import scan
from engine import WINDOWS
from copy_ui import copy_html
from price_data import acquire
from test_price_data import MockYF

class ScanTests(unittest.TestCase):
    def setUp(self):
        n=240; x=np.arange(n); c=100+4*np.sin(x*np.pi/5)
        self.d=pd.DataFrame(dict(Open=c-.3,High=c+1,Low=c-1,Close=c,Volume=1e6),index=pd.bdate_range('2025-01-01',periods=n))
        self.m=self.d.copy(); self.m[['Open','High','Low','Close']]*=np.linspace(1,.75,n)[:,None]
        self.base=pd.DataFrame([dict(ticker='9064.T',name='ヤマト',sector='1628.T'),dict(ticker='9861.T',name='吉野家',sector='1630.T')])
    def runscan(self,data,liquidity=0):
        return scan(self.base,data,'1306.T',WINDOWS,2.,self.d.index,False,liquidity)
    def test_missing_sector_keeps_shape(self):
        t,details,notes=self.runscan({'1306.T':self.m,'9064.T':self.d})
        self.assertEqual(len(t),1); self.assertEqual(t.iloc[0].analysis_class,'参考分析'); self.assertFalse(t.iloc[0].signal); self.assertTrue(pd.isna(t.iloc[0]['rank'])); self.assertIn('9064.T',details); self.assertEqual(set(notes['区分']),{'参考分析','価格未取得'})
    def test_full_and_partial_separate(self):
        t,_,notes=self.runscan({'1306.T':self.m,'9064.T':self.d,'9861.T':self.d,'1630.T':self.m})
        self.assertEqual(t.iloc[0].ticker,'9861.T'); self.assertEqual(t.iloc[0]['rank'],1); self.assertTrue(pd.isna(t.iloc[1]['rank']))
    def test_liquidity_keeps_reference(self):
        t,_,_=self.runscan({'1306.T':self.m,'9064.T':self.d,'1628.T':self.m},liquidity=1e12)
        self.assertFalse(t.iloc[0].eligible); self.assertFalse(t.iloc[0].signal)
    def test_no_prices(self):
        t,_,notes=self.runscan({'1306.T':self.m}); self.assertTrue(t.empty); self.assertEqual(len(notes),2); self.assertTrue((notes['区分']=='価格未取得').all())
    def test_shape_error_reported(self):
        with patch('scan.analyze',side_effect=ValueError('テストエラー')):
            t,_,notes=self.runscan({'1306.T':self.m,'9064.T':self.d})
        self.assertTrue(t.empty); self.assertIn('ValueError: テストエラー',notes.iloc[0]['理由'])
    def test_copy_safely_escaped(self):
        html=copy_html('日本語\n</textarea><script>alert(1)</script> & "')
        self.assertIn('&lt;/textarea&gt;&lt;script&gt;',html); self.assertNotIn('<script>alert(1)</script>',html); self.assertIn('navigator.clipboard.writeText',html); self.assertIn("execCommand('copy')",html)
    def test_individual_mode(self):
        yf=MockYF(self.d)
        with patch.object(yf,'download',side_effect=AssertionError('no batch expected')):
            data,fail,log=acquire(yf,'1306.T',['1628.T','1630.T'],['9064.T','9861.T'],self.d.index[0].date(),(self.d.index[-1]+pd.Timedelta(days=1)).date(),self.d.index[-1],self.d.index,individual_only=True)
        self.assertFalse(fail); self.assertEqual(len(data),5); self.assertEqual([t for t,repair in yf.calls if repair],['1306.T','9064.T','9861.T','1628.T','1630.T'])
    def test_batch_fallback_priority(self):
        yf=MockYF(self.d)
        with patch.object(yf,'download',return_value=pd.DataFrame()):
            data,fail,log=acquire(yf,'1306.T',['1628.T','1630.T'],['9064.T','9861.T'],self.d.index[0].date(),(self.d.index[-1]+pd.Timedelta(days=1)).date(),self.d.index[-1],self.d.index,stock_retries=1)
        self.assertIn('9064.T',data); self.assertIn('9861.T',fail); self.assertIn('1628.T',data); self.assertEqual([t for t,repair in yf.calls if repair][:2],['1306.T','9064.T'])

if __name__=='__main__': unittest.main()
