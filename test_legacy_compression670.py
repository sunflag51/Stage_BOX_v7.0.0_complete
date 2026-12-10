import unittest
import numpy as np
import pandas as pd
import compression670 as c


def fixture():
    idx=pd.bdate_range('2024-01-01',periods=190); x=np.arange(len(idx)); p=80+x*.15
    p[150:160]=[103,108,102,107,102,108,102,107,103,106]
    p[160:170]=[106,105.8,106.1,105.9,106.2,106,106.3,106.1,106.4,106.2]
    p[170:]=110+np.arange(20)*.3
    v=np.ones(len(x))*1000;v[170]=2200
    d=pd.DataFrame({'Open':p,'High':p+.4,'Low':p-.4,'Close':p,'Volume':v,'週ステージ':'第2ステージ継続'},index=idx)
    b=d.copy(); b[['Open','High','Low','Close']]=np.tile([100,101,99,100],(len(b),1));b['週ステージ']='ステージ3失速候補';return d,b

class CompressionTests(unittest.TestCase):
    def test_breakout_and_rvol(self):
        d,b=fixture(); z=c.features(d,b); a=z.iloc[170]
        self.assertAlmostEqual(a.RVOL20,2.2);self.assertEqual(a.市場局面,'ステージ3');self.assertTrue(a.圧縮);self.assertAlmostEqual(a.抵抗価格,d.High.iloc[160:170].max());self.assertIn(a.突破分類,c.CATEGORIES[:2]);self.assertTrue(z.iloc[169].圧縮監視)
    def test_no_future(self):
        d,b=fixture(); z=c.features(d,b); p=c.features(d.iloc[:171],b.iloc[:171]);pd.testing.assert_frame_equal(z.iloc[:171],p)
    def test_missing_and_stage(self):
        d,b=fixture();d.iloc[165,d.columns.get_loc('Volume')]=np.nan;z=c.features(d,b);self.assertFalse(z.iloc[170].判定可能);self.assertEqual(z.iloc[170].突破分類,'');b['週ステージ']='週足不足';self.assertFalse(c.features(d,b).判定可能.any())
    def test_outcomes(self):
        d,b=fixture();z=c.features(d,b);e=c.evaluate(d,b,z); row=next(r for r in e if r['日付']==d.index[170] and r['期間']==5);self.assertAlmostEqual(row['純騰落%'],(d.Close.iloc[175]/d.Open.iloc[171]*.999/1.001-1)*100);self.assertEqual(next(r for r in e if r['日付']==d.index[170] and r['期間']==20)['評価状態'],'未来不足')
    def test_dedup_quality(self):
        d,b=fixture();meta=pd.DataFrame([{'銘柄':'T','ETF':a,'価格品質区分':q} for a,q in [('A','要確認'),('B','再取得確認'),('C','再取得確認')]]);q=c.analyze(b,{(a,'T'):d for a in 'ABC'},meta);self.assertEqual(len(q['latest']),1);self.assertEqual(q['excluded'],1);self.assertEqual(q['latest'].ETF.iloc[0],'B')
    def test_breadth(self):
        d,b=fixture();b=b.copy();b.loc[b.index[-1],'Close']=97;d=d.copy();d.loc[d.index[-1],'Close']=d.Close.iloc[-2]*.97;z=c.breadth(b,{str(i):d for i in range(11)},{'A':d},11);self.assertEqual(z.日次診断.iloc[-1],'全面安・強い警戒');z=c.breadth(b,{'A':d},{'A':d},11);self.assertEqual(z.日次診断.iloc[-1],'判定保留')

if __name__=='__main__':unittest.main()
