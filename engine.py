"""BOX & RS research engine. No trading or order submission."""
import numpy as np
import pandas as pd

WINDOWS=(10,15,20,30,40)
COLS=['Open','High','Low','Close','Volume']

def clean(df):
    if df is None or df.empty: raise ValueError('価格取得なし')
    d=df[COLS].copy(); d.index=pd.to_datetime(d.index).tz_localize(None).normalize()
    if d.index.duplicated().any(): raise ValueError('日付重複')
    d=d.sort_index().apply(pd.to_numeric,errors='coerce')
    good=d.notna().all(axis=1)&np.isfinite(d).all(axis=1)&(d[['Open','High','Low','Close']]>0).all(axis=1)&(d.Volume>=0)&(d.High>=d[['Open','Low','Close']].max(axis=1))&(d.Low<=d[['Open','High','Close']].min(axis=1))
    return d.loc[good]

def indicators(d):
    c,h,l,v=d.Close,d.High,d.Low,d.Volume
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    mf=((2*c-h-l)/(h-l).replace(0,np.nan)).fillna(0)*v
    o=pd.DataFrame(index=d.index)
    o['ATR']=tr.rolling(14).mean(); o['CMF']=mf.rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    signed=np.sign(c.diff()).fillna(0)*v
    o['OBV']=signed.cumsum(); o['OBV20']=100*signed.rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    o['RVOL']=v/v.shift().rolling(20).mean().replace(0,np.nan)
    return o

def clusters(mask):
    return int((mask & ~mask.shift(fill_value=False)).sum())

def box(d,n,force_flat=False):
    # Last bar is assessment only. The boundaries are fitted exclusively to preceding bars.
    if len(d)<n+1: return None
    w=d.iloc[-n-1:-1]; last=d.iloc[-1]; p=float(last.Close)
    x=np.arange(n); half=n//2
    # Robust endpoint estimates: quantiles of each half, not hindsight swing points.
    lo1,lo2=[float(z.Low.quantile(.15)) for z in (w.iloc[:half],w.iloc[half:])]
    hi1,hi2=[float(z.High.quantile(.85)) for z in (w.iloc[:half],w.iloc[half:])]
    mid=float(w.Close.median()); gap=n/2
    ls,hs=(lo2-lo1)/gap,(hi2-hi1)/gap
    # classify on total window drift; flatten modest noise
    ld,hd=100*ls*n/mid,100*hs*n/mid
    if min(ld,hd)<-3 and max(ld,hd)<1: kind='下降型'
    elif ld>1.5 and hd>1.5: kind='上昇型'
    elif ld-hd>3 and ld>=0 and hd<=1.5: kind='収縮型'
    elif max(abs(ld),abs(hd))<=3.5: kind='水平型'; ls=hs=0; lo2=float(w.Low.quantile(.12)); hi2=float(w.High.quantile(.88))
    else: kind='不安定型'
    if force_flat:
        kind='水平型'; ls=hs=0; lo2=float(w.Low.quantile(.12)); hi2=float(w.High.quantile(.88))
    # Anchor at the center of second half and project just one bar.
    anchor=(half+n-1)/2
    lower=lo2+ls*(n-anchor); upper=hi2+hs*(n-anchor)
    if upper<=lower or lower<=0: return None
    width=upper-lower; pct=100*width/lower
    lowline=lo2+ls*(x-anchor); highline=hi2+hs*(x-anchor)
    tol=max(.17*width,.005*mid)
    lt=clusters(w.Low<=lowline+tol); ht=clusters(w.High>=highline-tol)
    inside=float(((w.Close>=lowline-tol)&(w.Close<=highline+tol)).mean())
    # Count alternating visits, merging consecutive visits to same side.
    visits=[]
    for j in range(n):
        a=w.Low.iloc[j]<=lowline[j]+tol; b=w.High.iloc[j]>=highline[j]-tol
        side='L' if a and not b else 'H' if b and not a else None
        if side and (not visits or visits[-1]!=side): visits.append(side)
    valid=kind in ('水平型','上昇型') and (not force_flat or (abs(hd)<=3.5 and ld>=-7 and hd>=-3.5)) and 3<=pct<=25 and lt>=2 and ht>=2 and len(visits)>=3 and inside>=.8
    score=(20 if kind in ('水平型','上昇型') else 7 if kind=='収縮型' else 0)+min(lt,3)*5+min(ht,3)*5+min(len(visits),5)*3+inside*20+(10 if 4<=pct<=15 else 4 if 3<=pct<=25 else 0)
    if not valid: score=min(score,55)
    return dict(window=n,model='水平帯' if force_flat else '傾き判定',kind=kind,lower=lower,upper=upper,width_pct=pct,position=100*(p-lower)/width,low_touches=lt,high_touches=ht,alternations=len(visits),inside=inside,low_slope=ld,high_slope=hd,valid=valid,box_score=score,ls=ls,hs=hs)

def aligned_return(d,ref,n):
    if ref is None or len(d)<n+1: return np.nan
    z=ref.Close.reindex(d.index[-n-1:]);
    if z.isna().any(): return np.nan
    return 100*((d.Close.iloc[-1]/d.Close.iloc[-n-1])/(z.iloc[-1]/z.iloc[0])-1)

def market_state(d, sessions=None):
    c=d.Close; r=c.pct_change(); ma=c.rolling(50).mean(); w=weekly(d,sessions)
    slope=float(w.Close.rolling(30).mean().diff(4).iloc[-1]) if len(w)>=34 else np.nan
    line=float(w.Close.rolling(30).mean().iloc[-1]) if len(w)>=30 else np.nan
    if r.iloc[-1]<=-.025: label='急落警戒'
    elif np.isfinite(slope) and w.Close.iloc[-1]<line and slope<0: label='下降型（第4候補）'
    elif c.iloc[-1]>ma.iloc[-1] and slope>0 and w.Close.iloc[-1]>line: label='上昇型（第2候補）'
    elif len(c)>=60 and c.iloc[-1]/c.tail(60).max()-1<-.05 and c.iloc[-1]>c.iloc[-6]: label='下落後の反発・再下落注意'
    else: label='横ばい・移行期（第1/3候補）'
    return label

def weekly(d,sessions=None):
    w=d.resample('W-FRI').agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).dropna()
    # Conservative: use only weeks ending strictly before current observed calendar week,
    # unless actual exchange session calendar proves the week is finished.
    end=d.index[-1]; cutoff=end+pd.Timedelta(days=(4-end.weekday())%7)
    if sessions is not None:
        a=sessions[(sessions>=cutoff-pd.Timedelta(days=4))&(sessions<=cutoff)]
        done=len(a)>0 and end>=a[-1]
    else: done=end.weekday()==4
    return w.loc[w.index<=cutoff] if done else w.loc[w.index<cutoff]

def analyze(d,market=None,sector=None,windows=WINDOWS,min_rr=2.,sessions=None,strict_sector=False,ind=None):
    if len(d)<max(64,max(windows)+1): raise ValueError('有効日足64本以上が必要')
    if sessions is not None:
        expected=sessions[(sessions>=d.index[-64])&(sessions<=d.index[-1])]
        if len(expected.difference(d.index)): raise ValueError('直近64本に取引日欠損')
    if d.Close.pct_change().tail(63).abs().max()>.40: raise ValueError('価格急変40%超・分割等を要確認')
    ind=ind if ind is not None else indicators(d); now=ind.iloc[-1]; p=float(d.Close.iloc[-1]); atr=float(now.ATR)
    if not np.isfinite(atr) or atr<=0 or not np.isfinite(now.CMF): raise ValueError('ATR/CMF不足')
    candidates=[b for n in windows for flat in (False,True) if (b:=box(d,n,flat)) is not None]
    if not candidates: raise ValueError('ボックス計算不可')
    b=max(candidates,key=lambda b:(b['valid'],b['box_score'],b['window'],b['model']=='傾き判定')); b=b.copy()
    m5,m20,m63=[aligned_return(d,market,n) for n in (5,20,63)]
    s20=aligned_return(d,sector,20); sec20=aligned_return(sector.loc[:d.index[-1]],market,20) if sector is not None and not sector.empty else np.nan
    md=market.Close.pct_change().reindex(d.index).tail(63) if market is not None else pd.Series(dtype=float)
    sd=d.Close.pct_change().reindex(md.index); mask=md<=-.01; count=int(mask.sum()); resist=float((sd[mask]-md[mask]).mean()*100) if count else np.nan
    w=weekly(d,sessions); ma=w.Close.rolling(30).mean(); wprice=float(w.Close.iloc[-1]) if len(w) else np.nan; ma30=float(ma.iloc[-1]) if len(w) else np.nan; slope=float(ma.diff(4).iloc[-1]) if len(w)>=34 else np.nan
    if sessions is not None and len(w)>=34:
        expected_week=sessions[(sessions>=w.index[-34]-pd.Timedelta(days=4))&(sessions<=w.index[-1])]
        if len(expected_week.difference(d.index)): slope=np.nan
    warning=bool(np.isfinite(slope) and slope<0 and wprice<ma30)
    pos=b['position']; lo=b['lower']; hi=b['upper']; target=hi-.12*(hi-lo); stop=lo-.5*atr
    rr=(target-p)/(p-stop) if stop<p<target else np.nan
    # Current bar or last three sessions tested support. Rebound is close > prior high (strong) or positive close with upper-half close.
    touched=bool(d.Low.tail(3).min()<=lo+.24*(hi-lo)); bar=d.iloc[-1]
    rebound=bool(p>d.High.iloc[-2] or (p>d.Close.iloc[-2] and p>bar.Open and p>=(bar.High+bar.Low)/2))
    cmfd=float(now.CMF-ind.CMF.iloc[-6]); obvd=float(now.OBV20-ind.OBV20.iloc[-6]); pressure=bool((now.CMF>=0 or cmfd>0) and (now.OBV20>=0 or obvd>0))
    market_ok=np.isfinite(m20) and m20>0 and np.isfinite(m63) and m63>0
    # Weak sectors not excluded by default: a strong independent stock remains eligible.
    sector_ok=np.isfinite(s20) and s20>0 and (not strict_sector or (np.isfinite(sec20) and sec20>0))
    relative_ready=market_ok and sector_ok
    emergency=False
    if market is not None and len(market)>1:
        emergency=bool(market.Close.pct_change().iloc[-1]<=-.025)
    if pos<0: status='下限割れ警戒'
    elif pos>100: status='上限突破候補（別戦略）'
    elif not b['valid']: status='形状確認待ち・未成立'
    elif warning: status='週足下降警戒'
    elif pos>=75: status='上限接近・利益余地小'
    elif pos<=55 and touched and rebound: status='反発候補'
    elif pos<=30: status='下限接近・反発待ち'
    else: status='中央・監視'
    signal=bool(status=='反発候補' and relative_ready and pressure and np.isfinite(rr) and rr>=min_rr and not emergency and np.isfinite(slope) and not warning)
    # Separate structural score from actionable timing. Missing comparison gets no points.
    strength=sum([10 if np.isfinite(m20) and m20>0 else 0,10 if np.isfinite(m63) and m63>0 else 0,10 if np.isfinite(s20) and s20>0 else 0,10 if np.isfinite(resist) and resist>0 else 0])
    timing=(15 if touched else 0)+(15 if rebound else 0)+(15 if pressure else 0)+(15 if np.isfinite(rr) and rr>=min_rr else 0)+(10 if 0<=pos<=40 else 0)
    score=.55*b['box_score']+.45*strength+ .35*timing-(15 if warning or pos<0 or pos>100 else 0)
    reasons=[]
    if not relative_ready: reasons.append('RS条件未成立/不足')
    if not pressure: reasons.append('CMF/OBV条件未成立')
    if not np.isfinite(rr) or rr<min_rr: reasons.append('利益損失比不足')
    if emergency: reasons.append('市場急落・見送り')
    if not np.isfinite(slope): reasons.append('週足履歴不足')
    if warning: reasons.append('週足30週線下・下向き')
    b.update(close=p,date=str(d.index[-1].date()),status=status,signal=signal,score=score,rs5=m5,rs20=m20,rs63=m63,sector_rs20=s20,sector_market20=sec20,down_resist=resist,down_days=count,cmf=float(now.CMF),cmf5=cmfd,obv20=float(now.OBV20),obv5=obvd,rvol=float(now.RVOL),atr=atr,week_close=wprice,ma30=ma30,ma30_slope=slope,week_date=str(w.index[-1].date()) if len(w) else '',target=target,stop=stop,rr=rr,upside=100*(target/p-1),risk=100*(1-stop/p),warning='／'.join(reasons) or '限定条件で警戒なし（安全保証なし）')
    return b,candidates

def backtest(d,market,sector,start,end,windows=WINDOWS,min_rr=2.,cost_bp=10,hold=10,sessions=None,strict_sector=False):
    """Individual, non-overlapping long-only trades; next open; frozen exit levels."""
    trades=[]; pos=None; pending=None; ind=indicators(d); start=pd.Timestamp(start); end=pd.Timestamp(end)
    for i in range(max(64,max(windows)+1),len(d)):
        day=d.index[i]; bar=d.iloc[i];
        if day>end: break
        if pos is None and pending:
            a=pending; pending=None; price=float(bar.Open)
            if (sessions is None or len(sessions[(sessions>pd.Timestamp(a['date']))&(sessions<=day)])==1) and a['stop']<price<a['target'] and (a['target']-price)/(price-a['stop'])>=min_rr:
                pos=dict(signal_date=a['date'],entry_date=day,entry=price,target=a['target'],stop=a['stop'],i=i)
        if pos:
            exitp=None; why=''
            if bar.Open<=pos['stop']: exitp=float(bar.Open); why='ギャップ損切り'
            elif bar.Open>=pos['target']: exitp=pos['target']; why='利確（保守的）'
            elif bar.Low<=pos['stop']: exitp=pos['stop']; why='損切り（同日両到達も優先）'
            elif bar.High>=pos['target']: exitp=pos['target']; why='利確'
            elif i-pos['i']+1>=hold: exitp=float(bar.Close); why='期間終了'
            if exitp is not None:
                ret=100*(exitp*(1-cost_bp/10000)/(pos['entry']*(1+cost_bp/10000))-1)
                trades.append(dict(signal_date=pos['signal_date'],entry_date=pos['entry_date'],exit_date=day,entry=pos['entry'],exit=exitp,target=pos['target'],stop=pos['stop'],return_pct=ret,reason=why)); pos=None
        if day<start or pos is not None or day>=end: continue
        try:
            a,_=analyze(d.iloc[:i+1],market.loc[:day] if market is not None else None,sector.loc[:day] if sector is not None else None,windows,min_rr,sessions,strict_sector,ind.iloc[:i+1])
            if a['signal']: pending=a
        except (ValueError,IndexError): pass
    # Mark remaining open trades separately; do not invent realized profit.
    return pd.DataFrame(trades),pos
