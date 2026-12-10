"""Offline deterministic tests. Run from the project root: python -m unittest discover -s tests -v"""
import unittest
import numpy as np
import pandas as pd
import stage670 as m


def fixture(asof_offset=0):
    idx=pd.bdate_range('2025-01-06',periods=300)
    sc=pd.DataFrame(index=idx); asof=idx[-1-asof_offset]
    c=100+np.arange(len(idx))*.1+4*np.sin(np.arange(len(idx))/8)
    d=pd.DataFrame({'Open':c-.5,'High':c+1,'Low':c-1,'Close':c,'Volume':1000.},index=idx).loc[:asof]
    x,w,sh=m.make_features(d,d,d,sc,asof)
    row=m.latest_row('DEMO','合成テスト',x,sh,'急変なし','');row['ETF']='DEMOETF';row['CMF20']=.12;row['OBV20日変化%']=6
    return x,w,sh,asof,row

class WeeklyTests(unittest.TestCase):
    def test_complete(self):
        x,w,sh,a,row=fixture();q=m.weekly_price_snapshot(x,w,sh,a,row)
        self.assertEqual(q['週の状態'],'確定済み');self.assertEqual(q['週確定日'],str(a.date()))
        self.assertAlmostEqual(q['30週線'],w.Close.tail(30).mean());self.assertAlmostEqual(q['確定週の直前12週高値'],w.High.iloc[-13:-1].max())
        self.assertAlmostEqual(q['次週抵抗候補'],w.High.tail(12).max());self.assertEqual(q['監視抵抗価格'],q['確定週の直前12週高値'])
        self.assertIn('CMF20：0.120',m.weekly_price_copy(q)); self.assertIn('週足重要価格',m.weekly_price_copy(q))
    def test_incomplete_week_price_jump(self):
        x,w,sh,a,row=fixture(3); x=x.copy();x.loc[a,'Close']=500
        q=m.weekly_price_snapshot(x,w,sh,a,row)
        self.assertEqual(q['週の状態'],'週途中（未確定）');self.assertLess(w.index[-1],a)
        self.assertEqual(q['日足終値'],500);self.assertEqual(q['確定週終値'],w.Close.iloc[-1]); self.assertEqual(q['監視抵抗価格'],w.High.tail(12).max())
        self.assertIn('週末待ち',q['週途中抵抗確認']);self.assertEqual(q['確定週高値突破'],'成立' if w.Close.iloc[-1]>sh.抵抗線.iloc[-1] else '未成立')
    def test_missing_data(self):
        x,w,sh,a,row=fixture();x=x.copy();x.loc[a,'Close']=np.nan; q=m.weekly_price_snapshot(x,w,sh,a,row);self.assertEqual(q['判定状態'],'判定保留')
        q=m.weekly_price_snapshot(x,w.iloc[:0],sh.iloc[:0],a,row);self.assertEqual(q['判定状態'],'判定保留')
        w=w.copy();w.iloc[-1,w.columns.get_loc('Close')]=np.nan;sh=m.stage_history(w);q=m.weekly_price_snapshot(x,w,sh,a,row);self.assertEqual(q['確定週高値突破'],'不明')
    def test_price_quality(self):
        x,w,sh,a,row=fixture();row['価格品質区分']='要確認';q=m.weekly_price_snapshot(x,w,sh,a,row);self.assertEqual(q['判定状態'],'品質注意・参考のみ')
    def test_pivot_confirmation(self):
        _,w,_,_,_=fixture();p=m.weekly_pivots(w);self.assertGreater(len(p),2)
        for _,r in p.iterrows():self.assertEqual(w.index.get_loc(r['確認日'])-w.index.get_loc(r['波の日付']),2)
        for i in range(3):
            short=w.iloc[:len(w)-i]; z=m.weekly_pivots(short);self.assertTrue((z['確認日']<=short.index[-1]).all())
        w=w.copy();w.iloc[-4,:4]=np.nan;self.assertTrue(m.weekly_pivots(w).empty)
    def test_break_failure(self):
        x,w,sh,a,row=fixture();w=w.copy();sh=sh.copy();sh['突破イベント']=False
        i=len(w)-4;sh.iloc[i,sh.columns.get_loc('突破イベント')]=True
        fixed=float(w.Close.iloc[-3])+1;sh.iloc[i,sh.columns.get_loc('抵抗線')]=fixed
        q=m.weekly_price_snapshot(x,w,sh,a,row);self.assertEqual(q['突破後4週失敗'],'警戒あり（履歴）');self.assertEqual(q['早期失敗日'],str(w.index[-3].date()))
        self.assertEqual(q['固定突破価格'],fixed)
        # Failure after 4 weeks is a current price warning, not an early failure.
        i=len(w)-6;sh['突破イベント']=False;sh.iloc[i,sh.columns.get_loc('突破イベント')]=True
        sh.iloc[i,sh.columns.get_loc('抵抗線')]=100.;w.loc[w.index[-1],'Close']=99.
        q=m.weekly_price_snapshot(x,w,sh,a,row);self.assertEqual(q['突破後4週失敗'],'4週以内の終値割れなし');self.assertEqual(q['固定突破価格維持'],'確定週終値で割れ')
    def test_pullback(self):
        x,w,sh,a,row=fixture();w=w.copy();sh=sh.copy();m30=float(sh.MA30.iloc[-1]);w.loc[w.index[-1],['Open','Low','Close']]=[m30,m30*.99,m30*1.02];w.loc[w.index[-2],'Close']=m30
        q=m.weekly_price_snapshot(x,w,sh,a,row);self.assertEqual(q['週足押し目'],'30週線付近・反発参考')
    def test_short_week(self):
        x,w,sh,a,row=fixture();w=w.copy();w.loc[w.index[-1],'Sessions']=4;sh=m.stage_history(w);q=m.weekly_price_snapshot(x,w,sh,a,row);self.assertTrue(np.isnan(q['週出来高比']))
    def test_chart_and_exports(self):
        x,w,sh,a,row=fixture();q=m.weekly_price_snapshot(x,w,sh,a,row)
        fig=m.weekly_price_figure(w,sh,q,52);self.assertGreater(len(fig.data),4);self.assertTrue(fig.to_json())
        o={'asof':a,'market':'米国株','market_row':pd.Series(row),'sectors':pd.DataFrame(columns=['銘柄']),'info':{'DEMO':(x,w,sh)}}
        r={'tab':pd.DataFrame([row]),'info':{('DEMOETF','DEMO'):(x,w,sh)}}
        ms,ss=m.weekly_price_tables(o,r);self.assertEqual(len(ms),1);self.assertEqual(len(ss),1);self.assertIn('確定週終値',ss.columns)
        # Actual report path without individual research data; includes new tables.
        import zipfile,io
        o.update(years=3,errors=pd.DataFrame(),log=pd.DataFrame())
        with zipfile.ZipFile(io.BytesIO(m.report(o))) as z:self.assertIn('週足重要価格/市場セクター.csv',z.namelist());self.assertIsNone(z.testzip())
    def test_holiday_week(self):
        idx=pd.bdate_range('2025-01-06',periods=10).delete(4);sc=pd.DataFrame(index=idx);a=idx[3]
        d=pd.DataFrame({'Open':100.,'High':102.,'Low':98.,'Close':101.,'Volume':1000.},index=idx).loc[:a]
        w=m.weekly(d,sc,a);self.assertEqual(w.index[-1],a);self.assertEqual(w.Sessions.iloc[-1],4)

if __name__=='__main__':unittest.main()
