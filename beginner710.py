"""Read-only presentation and historical comparisons; never promotes candidates."""
from io import BytesIO
import zipfile
import numpy as np
import pandas as pd

LABELS={1:'市場と全セクターを分析',2:'市場・セクター相談コピー',3:'探索方針の相談コピー',4:'補助研究を有効化',5:'選択された戦略で個別株を分析',6:'個別ランキング相談コピー',7:'ボックス下限・反発相談コピー',8:'個別銘柄相談コピー',9:'分析結果ZIPを保存',10:'取得診断相談コピー',11:'補助研究を終了（標準に戻す）',12:'前回業種比較相談コピー',13:'不足業種を個別再取得',14:'前回個別比較相談コピー'}

def label(n):return f'{n:02d}番｜{LABELS[n]}'

def box_ranking(tab):
    cols=['銘柄','名称','ETF','ステージ','終値','下限','上限','位置%','反発段階','反発状態','ボックス成立','下限崩壊','下限維持判定','利益損失比','CMF20','CMF5日差','OBV20正規化%','RVOL20','補助不足理由','標準候補','補助候補','候補成立','品質','期間','ボックス形','算定基準日']
    if tab.empty:return pd.DataFrame(columns=cols+['監視区分','下限距離%'])
    t=tab.reindex(columns=cols).copy(); n=pd.to_numeric(t['反発段階'],errors='coerce'); pos=pd.to_numeric(t['位置%'],errors='coerce'); p=pd.to_numeric(t['終値'],errors='coerce'); lo=pd.to_numeric(t['下限'],errors='coerce')
    t['下限距離%']=100*(p/lo-1).where(lo.gt(0)); warning=t['下限崩壊'].eq(True)|pos.lt(0)|t['反発状態'].eq('下限割れ警戒'); risk=t['ステージ'].astype(str).str.contains('ステージ4'); invalid=t['ボックス成立'].eq(False)
    t['監視区分']=np.select([warning,risk,n.isna(),invalid,t['補助候補'].eq('下限反発・研究条件成立')&n.eq(4),n.eq(4),n.eq(3),n.eq(2),n.eq(1),pos.gt(100),pos.ge(75)],['下限割れ警戒','下降ステージ警戒','判定不足','形状未成立','補助研究条件成立','反発確認候補','反発兆候','売り圧力減少候補','下限接近・待ち','上限突破・別研究','上限接近'],default='中央・形状等監視')
    t['_rank']=np.select([warning|risk,n.isna()|invalid,n.gt(0)],[-1,-2,n.fillna(0)],default=0)
    t=t.sort_values(['_rank','下限距離%','銘柄'],ascending=[False,True,True]).drop(columns='_rank'); return t

def sample_breadth(stocks, tickers, day, prior_day):
    changes=[]
    for k in set(tickers):
        d=stocks.get(k)
        if d is None or not {day,prior_day}.issubset(d.index):continue
        a,b=d.loc[prior_day,'Close'],d.loc[day,'Close']
        if np.isfinite(a) and np.isfinite(b) and a>0 and b>0:changes.append(b/a-1)
    return {'対象数':len(set(tickers)),'比較可能':len(changes),'上昇':sum(x>0 for x in changes),'下落':sum(x<0 for x in changes),'変わらず':sum(x==0 for x in changes),'不足':len(set(tickers))-len(changes)}

def read_prior(payload, market, current_day, source):
    with zipfile.ZipFile(BytesIO(payload)) as z:
        def read(name):
            if z.getinfo(name).file_size>30_000_000:raise ValueError('比較ファイルが大きすぎます')
            return pd.read_csv(z.open(name),dtype={'銘柄':str,'ETF':str})
        m=read('市場.csv').iloc[0]; s=read('セクター.csv')
        try:t=read('全銘柄.csv') if '全銘柄.csv' in z.namelist() else pd.DataFrame()
        except pd.errors.EmptyDataError:t=pd.DataFrame()
    prev=pd.Timestamp(m['基準日']); current=pd.Timestamp(current_day)
    if m.get('市場ETF')!=market or prev>=current:raise ValueError('同じ市場の過去日ZIPを選択してください')
    if m.get('データ源')!=source:raise ValueError('同じデータ源の結果ZIPを選択してください')
    return prev,s,t

def compare_frames(now,prior,key,fields,extra=()):
    if key not in now or key not in prior:return pd.DataFrame()
    cols=[c for c in [*fields,*extra] if c in now and c in prior]; a=now[[key,*cols]].drop_duplicates(key); b=prior[[key,*cols]].drop_duplicates(key)
    r=a.merge(b,on=key,how='outer',suffixes=(' 今回',' 前回'),indicator=True)
    r['比較状態']=r.pop('_merge').map({'both':'両日あり','left_only':'今回のみ','right_only':'前回のみ'}).astype(str)
    for c in fields:
        if c in cols:r[c+' 差']=pd.to_numeric(r[c+' 今回'],errors='coerce')-pd.to_numeric(r[c+' 前回'],errors='coerce')
    return r
