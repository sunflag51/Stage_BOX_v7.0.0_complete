"""Separate price/shape analysis from comparison and research eligibility."""
import pandas as pd
from engine import analyze


def scan(base,data,benchmark,windows,min_rr,sessions,strict,liquidity,range_only=True):
    rows=[]; details={}; notes=[]
    market=data[benchmark]
    for rec in base.itertuples(index=False):
        t=rec.ticker; sector=data.get(rec.sector)
        if t not in data:
            notes.append(dict(ticker=t,name=rec.name,sector=rec.sector,区分='価格未取得',理由='取得診断を参照')); continue
        d=data[t]
        try:
            a,allb=analyze(d,market,sector,windows,min_rr,sessions,strict,range_only=range_only)
            turnover=float((d.Close*d.Volume).tail(20).mean())
            complete=bool(sector is not None and pd.notna(a['sector_rs20']) and pd.notna(a['rs20']) and pd.notna(a['rs63']))
            liquid=turnover>=liquidity
            reasons=[]
            if not complete: reasons.append('市場・業種比較不足：形状参考のみ')
            if not liquid: reasons.append('流動性基準未満：参考のみ')
            a['comparison_complete']=complete; a['liquidity_ok']=liquid; a['turnover20']=turnover
            a['eligible']=complete and liquid
            if not a['eligible']:
                a['signal']=False
                a['warning']='／'.join(reasons+[a['warning']])
            a['analysis_class']='通常分析' if a['eligible'] else '参考分析'
            rows.append(dict(ticker=t,name=rec.name,sector=rec.sector,**a)); details[t]=allb
            notes.append(dict(ticker=t,name=rec.name,sector=rec.sector,区分=a['analysis_class'],理由='／'.join(reasons) or ('研究条件成立' if a['signal'] else a['warning'])))
        except Exception as e:
            notes.append(dict(ticker=t,name=rec.name,sector=rec.sector,区分='形状計算不可',理由=f'{type(e).__name__}: {e}'))
    table=pd.DataFrame(rows)
    if not table.empty:
        table=table.sort_values(['eligible','signal','timing_priority','strength_ok','valid','score'],ascending=False).reset_index(drop=True)
        ranks=table.eligible.cumsum().where(table.eligible).astype('Int64'); table.insert(0,'rank',ranks)
    return table,details,pd.DataFrame(notes,columns=['ticker','name','sector','区分','理由'])
