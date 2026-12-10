"""Price acquisition with explicit validation and bounded fallback. Inject yf for offline tests."""
from datetime import timedelta
import re
import pandas as pd
from engine import clean


def extract(raw, ticker, single=False):
    if raw is None or raw.empty:
        raise ValueError('配信元から価格データが返りませんでした')
    if isinstance(raw.columns, pd.MultiIndex):
        for level in range(raw.columns.nlevels):
            if ticker in raw.columns.get_level_values(level):
                x=raw.xs(ticker, axis=1, level=level)
                if isinstance(x.columns,pd.MultiIndex):
                    raise ValueError('未対応の価格列構造')
                return x
        raise ValueError(f'{ticker} の価格列なし')
    if not single:
        raise ValueError('複数銘柄取得なのに銘柄識別列なし')
    return raw


def validate(raw,ticker,start,end,expected,sessions,single=False):
    d=clean(extract(raw,ticker,single))
    d=d.loc[(d.index>=pd.Timestamp(start)) & (d.index<pd.Timestamp(end))]
    if d.empty: raise ValueError('指定期間の有効OHLCVなし')
    if d.index[-1]!=expected:
        raise ValueError(f'最新確定日不一致：期待 {expected.date()} / 取得 {d.index[-1].date()}')
    if len(d)<64: raise ValueError(f'有効日足不足：{len(d)}本（最低64本）')
    required=sessions[sessions<=expected][-64:]
    missing=required.difference(d.index)
    if len(required)<64 or len(missing):
        raise ValueError(f'直近64取引日の欠損：{len(missing)}日（'+', '.join(str(x.date()) for x in missing[-5:])+')')
    if (d.Close.pct_change().tail(63).abs()>.4).any():
        raise ValueError('直近64日内に40%超の価格急変（分割等を要確認）')
    return d


def individual(yf,ticker,start,end,expected,sessions,log):
    opts=dict(start=str(start),end=str(end),interval='1d',auto_adjust=True,timeout=15)
    attempts=[('個別history・修復あり',lambda: yf.Ticker(ticker).history(**opts,repair=True,raise_errors=True,actions=False)),
              ('個別history・修復なし',lambda: yf.Ticker(ticker).history(**opts,repair=False,raise_errors=True,actions=False)),
              ('単独download・修復なし',lambda: yf.download(ticker,**opts,repair=False,threads=False,progress=False,group_by='ticker',ignore_tz=True,multi_level_index=False))]
    for method,call in attempts:
        try:
            d=validate(call(),ticker,start,end,expected,sessions,True)
            log.append(dict(ticker=ticker,方法=method,結果='成功',詳細=f'{len(d)}本 / {d.index[-1].date()}'))
            return d
        except Exception as e:
            log.append(dict(ticker=ticker,方法=method,結果='失敗',詳細=f'{type(e).__name__}: {e}'))
            # Avoid hammering an explicit provider rate limit.
            if 'ratelimit' in type(e).__name__.lower() or 'too many requests' in str(e).lower() or '429' in str(e): break
    return None



def failure_guidance(log, ticker, expected, sessions):
    """Report actionable evidence; never accept stale data as current."""
    rows=[r for r in log if r.get('ticker')==ticker and r.get('結果')=='失敗']
    messages=[str(r.get('詳細','')) for r in rows]
    dependency=any('ModuleNotFoundError' in m and ('sklearn' in m or 'scikit-learn' in m) for m in messages)
    dates=[]
    for m in messages:
        match=re.search(r'最新確定日不一致：期待 (\d{4}-\d{2}-\d{2}) / 取得 (\d{4}-\d{2}-\d{2})',m)
        if match and match.group(1)==str(pd.Timestamp(expected).date()):
            d=pd.Timestamp(match.group(2))
            if d<expected and d in sessions: dates.append(d)
    return {'sklearn_missing':dependency,'last_observed':max(dates).date().isoformat() if dates else None}


def acquire(yf,benchmark,sectors,tickers,start,end,expected,sessions,stock_retries=8,progress=None,individual_only=False):
    data={}; fail={}; log=[]
    def notify(msg):
        if progress: progress(msg)
    def limited(msg):
        msg=str(msg).lower()
        return 'ratelimit' in msg or 'too many requests' in msg or '429' in msg
    def one(t):
        notify(f'{t} を個別取得中')
        d=individual(yf,t,start,end,expected,sessions,log)
        if d is not None: data[t]=d; fail.pop(t,None); return True
        fail[t]=log[-1]['詳細']; return False
    one(benchmark)
    if benchmark not in data: return data,fail,log
    # Fetch requested stocks before the full sector list, so benchmark success
    # followed by many sector calls does not exhaust the stock request budget.
    others=list(dict.fromkeys([*tickers,*sectors])); others=[t for t in others if t!=benchmark]
    def stop_remaining():
        for t in others:
            if t not in data and t not in fail:
                fail[t]='配信元の取得制限のため未取得'
                log.append(dict(ticker=t,方法='取得見送り',結果='失敗',詳細=fail[t]))
        return data,fail,log
    if individual_only:
        for t in others:
            if not one(t) and limited(fail[t]): return stop_remaining()
        return data,fail,log
    opts=dict(start=str(start),end=str(end),interval='1d',auto_adjust=True,repair=False,progress=False,threads=False,group_by='ticker',ignore_tz=True,timeout=15)
    for i in range(0,len(others),8):
        group=others[i:i+8]; notify(f'個別株・業種を取得中 {i+1}〜{i+len(group)} / {len(others)}')
        try: raw=yf.download(group,**opts)
        except Exception as e:
            for t in group:
                fail[t]=f'{type(e).__name__}: {e}'; log.append(dict(ticker=t,方法='一括取得・修復なし',結果='失敗',詳細=fail[t]))
            if limited(e): return stop_remaining()
            continue
        for t in group:
            try:
                d=validate(raw,t,start,end,expected,sessions,len(group)==1); data[t]=d
                log.append(dict(ticker=t,方法='一括取得・修復なし',結果='成功',詳細=f'{len(d)}本 / {d.index[-1].date()}'))
            except Exception as e:
                fail[t]=f'{type(e).__name__}: {e}'; log.append(dict(ticker=t,方法='一括取得・修復なし',結果='失敗',詳細=fail[t]))
    # Recover stock prices first; sector gaps must not prevent shape analysis.
    missing_stocks=[t for t in tickers if t in fail]; missing_sectors=[t for t in sectors if t in fail and t not in tickers]
    for t in [*missing_stocks[:stock_retries],*missing_sectors[:6]]:
        if not one(t) and limited(fail[t]): return stop_remaining()
    return data,fail,log
