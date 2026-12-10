import unittest
from io import BytesIO
import zipfile
import pandas as pd
from beginner710 import LABELS,label,box_ranking,sample_breadth,compare_frames,read_prior
from copy_ui import copy_html

class BeginnerTests(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(len({label(i) for i in LABELS}),len(LABELS));self.assertIn('07番',copy_html('hello',label(7)))
    def test_warning_and_standard_not_promoted(self):
        t=pd.DataFrame([{'銘柄':'A','ステージ':'第2ステージ継続','ボックス成立':True,'反発段階':4,'位置%':20,'候補成立':True,'標準候補':'押し目','補助候補':'なし'}, {'銘柄':'B','反発段階':4,'位置%':5,'下限崩壊':True,'ボックス成立':True}, {'銘柄':'C','反発段階':4,'位置%':5,'ボックス成立':False}, {'銘柄':'D','反発段階':4,'位置%':5,'ボックス成立':True,'ステージ':'ステージ4下降候補'}]);r=box_ranking(t).set_index('銘柄');self.assertEqual(r.loc['A','監視区分'],'反発確認候補');self.assertEqual(r.loc['B','監視区分'],'下限割れ警戒');self.assertEqual(r.loc['C','監視区分'],'形状未成立');self.assertEqual(r.loc['D','監視区分'],'下降ステージ警戒');self.assertEqual(r.index[0],'A')
    def test_empty(self):self.assertTrue(box_ranking(pd.DataFrame()).empty)
    def test_compare_missing(self):
        a=pd.DataFrame({'銘柄':['A','B'],'反発段階':[3,1]});b=pd.DataFrame({'銘柄':['A','C'],'反発段階':[2,4]});r=compare_frames(a,b,'銘柄',['反発段階']).set_index('銘柄');self.assertEqual(r.loc['A','反発段階 差'],1);self.assertTrue(pd.isna(r.loc['B','反発段階 差']));self.assertEqual(r.loc['C','比較状態'],'前回のみ')
    def test_breadth_missing(self):
        p,d=pd.to_datetime(['2026-12-09','2026-12-10']);s={'A':pd.DataFrame({'Close':[100,101]},index=[p,d]),'B':pd.DataFrame({'Close':[100,98]},index=[p,d])};r=sample_breadth(s,['A','A','B','C'],d,p);self.assertEqual(r,{'対象数':3,'比較可能':2,'上昇':1,'下落':1,'変わらず':0,'不足':1})
    def test_prior_validation(self):
        b=BytesIO();
        with zipfile.ZipFile(b,'w') as z:
            z.writestr('市場.csv','基準日,市場ETF,データ源\n2026-12-09,1306.T,ライブ株価取得\n');z.writestr('セクター.csv','ETF,RS5\n1626.T,1\n')
        prev,s,t=read_prior(b.getvalue(),'1306.T','2026-12-10','ライブ株価取得');self.assertEqual(str(prev.date()),'2026-12-09');self.assertTrue(t.empty)
        for market,day,source in [('SPY','2026-12-10','ライブ株価取得'),('1306.T','2026-12-09','ライブ株価取得'),('1306.T','2026-12-10','保存')]:
            with self.assertRaises(ValueError):read_prior(b.getvalue(),market,day,source)
if __name__=='__main__':unittest.main()
