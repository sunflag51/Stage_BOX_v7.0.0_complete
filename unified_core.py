"""Market-first research router. No orders. Standard and optional hypotheses are isolated."""
import numpy as np
import pandas as pd
import stage670 as old
from engine import indicators, rebound_box, aligned_return

VERSION='7.1.0'
STAGE='第2ステージ探索'
WAIT='静観・新規候補なし'
BOX='補助研究：下限反発'
WINDOWS=(10,15,20,30,40,60,90,120)
COLS=old.COLS

def quality(d, sessions, day):
    if d is None or d.empty: return '価格未取得'
    required=sessions[sessions<=day][-252:]
    if len(required)<252 or not required.isin(d.index).all(): return '直近252営業日不足・欠損'
    q=d.reindex(required)[COLS]
    if not np.isfinite(q.to_numpy(dtype=float)).all() or (q.Volume<0).any(): return '価格・出来高欠損'
    if not ((q[COLS[:4]]>0).all(axis=1)&q.High.ge(q[['Open','Close','Low']].max(axis=1))&q.Low.le(q[['Open','Close','High']].min(axis=1))).all(): return 'OHLC不整合'
    ratios=q.Close/q.Close.shift()
    if (ratios.gt(1.4)|ratios.lt(1/1.4)).any(): return '価格急変・分割等要確認'
    if (q.Volume.tail(20)<=0).any(): return '直近出来高不足'
    return ''

def features(d,m,s,sc,day):
    sessions=sc.index[sc.index<=day]
    def align(a): return a.loc[:day].reindex(sessions[sessions>=a.index.min()])
    return old.make_features(align(d),align(m),align(s),sc,day)

def stage_label(label):
    if 'ステージ4' in label: return 4
    if 'ステージ3' in label: return 3
    if '第2ステージ' in label: return 2
    if '1→2' in label: return 1
    return 0

def route(stage, quality_ok, coverage, severe, market_gate, auxiliary=False, box_safe=True):
    if not quality_ok or coverage<.8: return WAIT,'市場データまたはセクター取得率80%未満'
    if severe or stage==4: return WAIT,'第4候補または急落・支持崩壊警戒（補助も停止）'
    if stage==2 and market_gate: return STAGE,'確定週足第2候補・日足市場条件成立'
    if stage==3 and auxiliary and box_safe: return BOX,'第3候補・独自仮説を明示的に有効化（標準は静観）'
    return WAIT, '第1候補・第3候補・方向未確認、または日足市場条件不足'

def overview(data, bench, sectors, sc, day, auxiliary=False):
    day=pd.Timestamp(day); sessions=sc.index; d=data.get(bench); issue=quality(d,sessions,day)
    rows=[]; infos={}; mrow={'基準日':str(day.date()),'市場ETF':bench,'ステージ':'判定保留','標準':WAIT,'現在の探索':WAIT,'理由':issue or '未計算'}
    if issue: return mrow,pd.DataFrame([{'ETF':t,'業種':n,'品質':quality(data.get(t),sessions,day)} for t,n in sectors.items()]),infos
    x,w,sh=features(d,d,d,sc,day); a=sh.iloc[-1]; z=x.iloc[-1]; stage=stage_label(a['ステージ'])
    # Daily safety overlay, not a new weekly stage. Weekly support uses prior 12 completed weeks.
    daily=float((x.Close.iloc[-1]/x.Close.iloc[-2]-1)*100)
    support=float(a['支持参考']); severe=bool(daily<=-2.5 or (np.isfinite(support) and z.Close<support))
    gate=bool(old.market_ok(x).iloc[-1]) and not bool(z.警戒)
    for t,n in sectors.items():
        q=data.get(t); err=quality(q,sessions,day); r={'ETF':t,'業種':n,'品質':err or '基本検査済（独立照合なし）'}
        if not err:
            try:
                sx,sw,ss=features(q,d,d,sc,day); infos[t]=(sx,sw,ss); sr=ss.iloc[-1]; zz=sx.iloc[-1]
                clean=q.loc[:day]; bm=d.loc[:day]; mr=bm.Close.pct_change().reindex(clean.index).tail(63); rr=clean.Close.pct_change().reindex(mr.index); mask=(mr<=-.01)&rr.notna()
                r.update({'ステージ':sr['ステージ'],'RS5':aligned_return(clean,bm,5),'RS20':aligned_return(clean,bm,20),'RS63':aligned_return(clean,bm,63),'RS126':aligned_return(clean,bm,126),'RS252':aligned_return(clean,bm,252),'下落耐性pt':float((rr[mask]-mr[mask]).mean()*100),'下落日数':int(mask.sum()),'標準業種条件':bool(old.sector_ok(sx).iloc[-1]) and not bool(zz.警戒),'補助業種条件':(stage_label(sr['ステージ'])==2 or sr['ステージ']=='上昇形・突破確認待ち') and zz.Close>=sr.MA30 and aligned_return(clean,bm,63)>0 and not bool(zz.警戒)})
            except Exception as e: r['品質']=f'計算失敗: {e}'
        if err and q is not None and not q.empty:
            # Reference-only short RS: require every matching close, never promote incomplete sector.
            for n in (5,20,63,126,252):
                ix=sessions[sessions<=day][-(n+1):]
                if len(ix)==n+1 and ix.isin(q.index).all() and ix.isin(d.index).all():
                    a1=q.reindex(ix); a2=d.reindex(ix)
                    if np.isfinite(a1.Close).all() and a1.Close.gt(0).all() and (a1.Close/a1.Close.shift()).dropna().between(1/1.4,1.4).all():
                        r[f'参考RS{n}']=aligned_return(a1,a2,n)
            r['標準業種条件']=False;r['補助業種条件']=False
        rows.append(r)
    tab=pd.DataFrame(rows); coverage=len(infos)/len(sectors); box_safe=not severe and np.isfinite(a.MA30) and z.Close>=.95*a.MA30
    # Require evidence that some sectors are viable; do not manufacture a route in a universally weak tape.
    std_ok=tab.get('標準業種条件',pd.Series(False,index=tab.index)).eq(True).any()
    aux_ok=tab.get('補助業種条件',pd.Series(False,index=tab.index)).eq(True).any()
    standard,why=route(stage,True,coverage,severe,gate and std_ok,False,box_safe)
    choice,reason=route(stage,True,coverage,severe,gate and std_ok,auxiliary,box_safe and aux_ok)
    # Unknown weekly status or missing last complete week is never upgraded.
    mrow.update({'ステージ':a['ステージ'],'確定週日':str(w.index[-1].date()),'終値':float(z.Close),'確定週終値':float(a['週終値']),'30週線':float(a.MA30),'30週線4週変化%':float(a['傾き4週']),'12週支持参考':support,'前日比%':daily,'20日騰落%':float((x.Close.iloc[-1]/x.Close.iloc[-21]-1)*100),'市場条件':gate,'急落・支持警戒':severe,'業種取得':f'{len(infos)}/{len(sectors)}','標準業種成立数':int(tab.get('標準業種条件',pd.Series(False,index=tab.index)).eq(True).sum()),'補助業種成立数':int(tab.get('補助業種条件',pd.Series(False,index=tab.index)).eq(True).sum()),'標準':standard,'標準理由':why,'現在の探索':choice,'理由':reason,'補助有効':auxiliary,'価格品質':'基本検査済（独立照合なし）'})
    mrow.update({'週足第2条件':stage==2,'日足終値が30週線超':bool(z.Close>z.MA30),'30週線20営業日前比上昇':bool(z.MA30>x.MA30.shift(20).iloc[-1]),'日足警戒なし':not bool(z.警戒),'市場日足急落なし':daily>-2.5,'12週支持参考維持':bool(np.isfinite(support) and z.Close>=support),'業種取得率80%以上':coverage>=.8,'標準適格業種あり':bool(std_ok),'補助適格業種あり':bool(aux_ok),'補助30週線95%以上':bool(np.isfinite(a.MA30) and z.Close>=.95*a.MA30)})
    if 'RS63' in tab: tab=tab.sort_values('RS63',ascending=False,na_position='last')
    infos[bench]=(x,w,sh)
    return mrow,tab,infos

def structural_box(d):
    ind=indicators(d); candidates=[]
    for n in WINDOWS:
        for flat in (False,True):
            b=rebound_box(d,n,flat,ind)
            if b is None: continue
            # Strict flat-model guard; never use lower lows as a flat support.
            if flat and max(abs(b['low_slope']),abs(b['high_slope']))>3.5: b['valid']=False
            candidates.append(b)
    if not candidates:return None
    return max(candidates,key=lambda b:(b['valid'],b['box_score'],b['window'],not b['model']=='水平帯'))

def stock_row(t,name,etf,d,m,s,sc,day,mode,secrow):
    issue=quality(d,sc.index,day); out={'銘柄':t,'名称':name,'ETF':etf,'標準候補':'なし','補助候補':'なし','品質':issue or '基本検査済（独立照合なし）'}
    if issue:return out
    if mode not in (STAGE,BOX):
        out['品質']='静観：個別判定なし';return out
    for ref,label in [(m,'市場'),(s,'業種')]:
        if (err:=quality(ref,sc.index,day)):
            out['品質']=label+' '+err;return out
    x,w,sh=features(d,m,s,sc,day); z=x.iloc[-1]; a=sh.iloc[-1]; clean=d.loc[:day]; ind=indicators(clean); now=ind.iloc[-1]
    out.update({'ステージ':a['ステージ'],'終値':float(z.Close),'30週線':float(a.MA30),'30週線4週変化%':float(a['傾き4週']),'特徴':z.形状,'形状シグナル':z.形状シグナル,'警戒':bool(z.警戒),'対市場RS5':aligned_return(clean,m.loc[:day],5),'対市場RS20':aligned_return(clean,m.loc[:day],20),'対市場RS63':aligned_return(clean,m.loc[:day],63),'対市場RS126':aligned_return(clean,m.loc[:day],126),'対市場RS252':aligned_return(clean,m.loc[:day],252),'対業種RS63':aligned_return(clean,s.loc[:day],63),'CMF20':float(now.CMF),'CMF5日差':float(now.CMF-ind.CMF.iloc[-6]),'OBV20正規化%':float(now.OBV20),'RVOL20':float(now.RVOL),'固定突破価格':float(z['固定突破価格'])})
    # Standard uses the old stage engine's price, relative strength and volume signal unchanged, plus market/sector hard gate.
    if mode==STAGE and secrow.get('標準業種条件')==True and bool(z.形状シグナル) and not bool(z.警戒): out['標準候補']=z.形状シグナル
    if mode in (BOX,STAGE):
        try:b=structural_box(clean)
        except Exception as e:
            out['ボックス診断']=f'計算失敗: {e}';b=None
        if b:
            out.update({'ボックス形':b['kind'],'ボックス成立':bool(b['valid']),'期間':b['window'],'算定基準日':b['fit_date'],'下限':b['lower'],'上限':b['upper'],'位置%':b['position'],'下限接触':b['low_touches'],'上限接触':b['high_touches'],'反発状態':b['status'],'反発段階':b['timing_priority'],'下限崩壊':b['support_broken'],'下限維持判定':not b['support_broken'] and b['position']>=0,'目標参考':b['target'],'損失限定参考':b['stop'],'利益損失比':b['rr']})
            strong=stage_label(a['ステージ'])==2 and z.Close>=a.MA30 and out['対市場RS63']>0 and out['対業種RS63']>0 and out['対市場RS5']>0
            liquid=(clean.Close*clean.Volume).tail(20).mean()>=(1e8 if t.endswith('.T') else 1e6)
            checks={'業種条件':secrow.get('補助業種条件')==True,'第2・RS条件':strong,'流動性':liquid,'日足警戒なし':not bool(z.警戒),'形状成立':b['valid'],'下限維持':not b['support_broken'] and b['position']>=0,'反発確認':b['timing_priority']==4,'需給改善':b['pressure'],'利益損失比2以上':np.isfinite(b['rr']) and b['rr']>=2}
            out['補助不足理由']='／'.join(k for k,v in checks.items() if not v) or 'なし（限定条件）'
            if mode==BOX and all(checks.values()):out['補助候補']='下限反発・研究条件成立'
    return out
