from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin
import zipfile
import re
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import requests
from bs4 import BeautifulSoup
import pandas_market_calendars as mcal
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from price_data import acquire
from scan import scan
from copy_ui import consultation
from engine import clean, analyze, indicators, backtest, market_state, aligned_return, weekly, market_context, WINDOWS

VERSION='1.1.0'
BASE=Path(__file__).parent
JP_NAMES=['食品','エネルギー資源','建設・資材','素材・化学','医薬品','自動車・輸送機','鉄鋼・非鉄','機械','電機・精密','情報通信・サービスその他','電力・ガス','運輸・物流','商社・卸売','小売','銀行','金融（除く銀行）','不動産']
JP={f'{1617+i}.T':n for i,n in enumerate(JP_NAMES)}
US=dict(XLB='素材',XLC='通信サービス',XLE='エネルギー',XLF='金融',XLI='資本財',XLK='情報技術',XLP='生活必需品',XLRE='不動産',XLU='公益',XLV='ヘルスケア',XLY='一般消費財')
JPX='https://www.jpx.co.jp/markets/statistics-equities/misc/01.html'
JPX_FALLBACK='https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls'

@st.cache_data(ttl=3600,show_spinner=False)
def jpx_list(upload=None):
    if upload is None:
        resp=requests.get(JPX,timeout=20); resp.raise_for_status()
        soup=BeautifulSoup(resp.text,'html.parser')
        links=[urljoin(JPX,a.get('href','')) for a in soup.select('a[href]') if re.search(r'data_j\.xlsx?(?:\?|$)',a.get('href',''),re.I)]
        url=links[0] if links else JPX_FALLBACK
        r=requests.get(url,timeout=30); r.raise_for_status(); upload=r.content
    f=pd.read_excel(BytesIO(upload),dtype=str)
    f=f[f['市場・商品区分'].str.contains('内国株',na=False)].copy()
    f['ticker']=f['コード'].str.strip()+'.T'; f['name']=f['銘柄名']
    # Match JPX published 17-sector names, not guessed numeric codes.
    aliases={n.replace('・','').replace(' ','').replace('（','(').replace('）',')'):k for k,n in JP.items()}
    def map_sector(n):
        n=str(n).replace('・','').replace(' ','').replace('　','').replace('（','(').replace('）',')')
        return aliases.get(n,'')
    f['sector']=f['17業種区分'].map(map_sector)
    f['size']=pd.to_numeric(f['規模コード'],errors='coerce').fillna(9999) if '規模コード' in f else 9999
    if not f.sector.ne('').all():
        # Rows with no assigned industry are ineligible; unknown industry labels must not be silently remapped.
        unknown=f.loc[f.sector=='','17業種区分'].dropna().unique().tolist()
        if any(str(x) not in ('-','－','その他') for x in unknown): raise ValueError(f'未対応業種名: {unknown}')
    f=f[f.sector!=''].sort_values(['size','ticker'])
    if f.empty: raise ValueError('JPX業種分類の読み取り失敗')
    return f[['ticker','name','sector','size']].drop_duplicates('ticker'),str(f['日付'].iloc[0]) if '日付' in f else '不明'

def csv_bytes(x): return x.to_csv(index=False).encode('utf-8-sig')

def zip_data(files):
    b=BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items(): z.writestr(k,v)
    return b.getvalue()

def chart(d,a):
    ind=indicators(d); x=d.tail(90); ind=ind.reindex(x.index)
    fig=make_subplots(rows=4,cols=1,shared_xaxes=True,row_heights=[.53,.15,.16,.16],vertical_spacing=.035,subplot_titles=['日足・ボックス','出来高','CMF20','OBV（累積）'])
    fig.add_trace(go.Candlestick(x=x.index,open=x.Open,high=x.High,low=x.Low,close=x.Close,increasing_line_color='#d62828',decreasing_line_color='#16834b',name='株価'),row=1,col=1)
    for n,color in [(20,'#d29c25'),(50,'#3478b9'),(200,'#7859a6')]: fig.add_trace(go.Scatter(x=x.index,y=d.Close.rolling(n).mean().reindex(x.index),name=f'{n}日線',line=dict(color=color,width=1)),row=1,col=1)
    n=a['window']; lag=int(a.get('fit_lag',1)); idx=d.index[-n-lag:]; offset=np.arange(-len(idx)+1,1)
    for key,sl,col,label in [('lower','ls','#16834b','下限'),('upper','hs','#d62828','上限')]:
        fig.add_trace(go.Scatter(x=idx,y=a[key]+a[sl]*offset,mode='lines',name=label,line=dict(color=col,dash='dash',width=2)),row=1,col=1)
    fig.add_vrect(x0=d.index[-3],x1=d.index[-1],fillcolor='#d7e8f5',opacity=.18,line_width=0,row=1,col=1)
    for key,col in [('target','#d62828'),('stop','#777')]: fig.add_hline(y=a[key],line_dash='dot',line_color=col,row=1,col=1)
    fig.add_trace(go.Bar(x=x.index,y=x.Volume,name='出来高',marker_color=np.where(x.Close>=x.Open,'#d62828','#16834b')),row=2,col=1)
    fig.add_trace(go.Scatter(x=x.index,y=ind.CMF,name='CMF20'),row=3,col=1); fig.add_hline(y=0,row=3,col=1,line_dash='dot')
    fig.add_trace(go.Scatter(x=x.index,y=ind.OBV,name='OBV'),row=4,col=1)
    fig.update_layout(template='plotly_white',height=800,margin=dict(l=10,r=10,t=45,b=15),xaxis_rangeslider_visible=False,legend=dict(orientation='h'),hovermode='x unified')
    for r in range(1,5): fig.update_xaxes(rangebreaks=[dict(bounds=['sat','mon'])],row=r,col=1)
    return fig

st.set_page_config(page_title='BOX & RS v1.1.0',layout='wide')
st.title('BOX & RS v1.1.0')
st.caption('第3ステージ市場・下限反発探索特化版｜独立版｜自動発注なし')
st.info('上限突破ではなく、下限接近→売り圧力減少→反発兆候→反発確認を優先。第3候補は簡易判定であり、確定ではありません。')
region=st.radio('市場',['日本株','米国株'],horizontal=True)
japan=region=='日本株'; sectors=JP if japan else US; benchmark='1306.T' if japan else 'SPY'
tz=ZoneInfo('Asia/Tokyo' if japan else 'America/New_York'); today=datetime.now(tz).date(); default=today-timedelta(days=1)
asof=st.date_input('基準日（確定日足のみ・当日は除外）',default,max_value=default)
cal=mcal.get_calendar('JPX' if japan else 'NYSE'); sessions=cal.valid_days(start_date=asof-timedelta(days=1100),end_date=asof+timedelta(days=10)).tz_localize(None).normalize(); expected=sessions[sessions<=pd.Timestamp(asof)][-1]
st.caption(f'予定最新確定日：{expected.date()}　当日足は保守的に除外。')
mode=st.radio('探索範囲',['登録銘柄（初回おすすめ）','ヤマト・吉野家の2銘柄（動作確認）','JPX自動取得・業種別探索','CSV銘柄一覧'] if japan else ['登録銘柄（初回おすすめ）','CSV銘柄一覧'],horizontal=False)
base=pd.read_csv(BASE/('japan_watchlist.csv' if japan else 'us_watchlist.csv'))
source='同梱の代表銘柄（全銘柄ではない）'
if mode=='ヤマト・吉野家の2銘柄（動作確認）':
    base=base[base.ticker.isin(['9064.T','9861.T'])]; source='動作確認用2銘柄（9064.T・9861.T）'
elif mode=='JPX自動取得・業種別探索':
    upl=st.file_uploader('自動取得に失敗した場合：JPX上場銘柄一覧 XLS/XLSX',type=['xls','xlsx'])
    chosen=st.multiselect('探索する業種（初期値：全17業種）',list(sectors),default=list(sectors),format_func=lambda x:sectors[x])
    limit=st.slider('1業種の探索上限（規模区分優先）',5,100,20,5)
    try:
        jpx,stamp=jpx_list(upl.getvalue() if upl else None); base=jpx[jpx.sector.isin(chosen)].groupby('sector',group_keys=False).head(limit)[['ticker','name','sector']]
        # Include reference tickers explicitly only if selected sector; do not grant special ranking.
        refs=pd.read_csv(BASE/'japan_watchlist.csv'); refs=refs[refs.ticker.isin(['9064.T','9861.T']) & refs.sector.isin(chosen)]
        base=pd.concat([base,refs]).drop_duplicates('ticker'); source=f'JPX上場銘柄一覧 {stamp}・規模優先（参照2銘柄を追加）'
    except Exception as e:
        st.error(f'JPX取得失敗：{e}。ファイルをアップロードするか登録銘柄へ変更してください。'); st.stop()
elif mode=='CSV銘柄一覧':
    up=st.file_uploader('ticker,name,sector 列のCSV',type=['csv'])
    st.download_button('CSV見本',csv_bytes(base),'watchlist_example.csv')
    if up is None: st.stop()
    try: base=pd.read_csv(up,dtype=str); base=base[['ticker','name','sector']]; source='ユーザー提供CSV（所属は自己確認）'
    except Exception as e: st.error(str(e)); st.stop()
base=base.dropna(subset=['ticker','sector']).copy(); base['ticker']=base.ticker.astype(str).str.strip().str.upper(); base['sector']=base.sector.astype(str).str.strip().str.upper()
base=base[base.sector.isin(sectors)&base.ticker.str.match(r'^[A-Z0-9.\-]+$')].drop_duplicates('ticker')
if base.empty: st.error('有効な銘柄がありません'); st.stop()
range_only=st.radio('研究する市場環境',['横ばい・移行期のみ（第3候補を重視）','上昇市場も含める'],index=0)== '横ばい・移行期のみ（第3候補を重視）'
st.caption('どちらの設定でも市場急落・第4候補・下落後の反発警戒時は研究条件未成立。形状分析・監視は継続します。')
with st.expander('詳細設定',expanded=False):
    windows=tuple(st.multiselect('ボックス期間（営業日）',list(WINDOWS),default=list(WINDOWS)))
    min_rr=st.slider('最低利益／損失比',1.,4.,2.,.25)
    strict=st.checkbox('セクター自身も市場より強いことを必須にする',False)
    liquidity=st.number_input('最低20日平均売買代金（円／ドル）',min_value=0,value=100000000 if japan else 1000000,step=1000000 if japan else 100000)
    stock_retries=st.slider('取得失敗した個別株の再取得上限',0,20,8)
    top=st.slider('ランキング表示数',20,100,20,10)
    bt_start=st.date_input('バックテスト開始',max(asof-timedelta(days=45),asof-timedelta(days=365)),max_value=asof)
    cost=st.number_input('片道コスト（bp）',0,200,10); hold=st.slider('最大保有営業日',3,20,10)
individual_only=st.checkbox('個別取得モード（一括取得に失敗する場合）', value=mode=='ヤマト・吉野家の2銘柄（動作確認）')
fetch_sectors=list(dict.fromkeys(base.sector)) if mode=='ヤマト・吉野家の2銘柄（動作確認）' else list(sectors)
if not windows: st.warning('期間を1つ以上選択'); st.stop()
st.write(f'候補元：{source}｜対象 {len(base)} 銘柄')
st.caption('過去日付に現時点の構成銘柄を使う場合、生存者バイアスがあります。ETF実保有一覧ではありません。')
key=(region,str(asof),mode,source,tuple(base.ticker),tuple(base.sector),windows,min_rr,strict,liquidity,stock_retries,individual_only,range_only)
if st.button('市場・セクター・個別株を一括分析',type='primary'):
    st.session_state.pop('result',None)
    st.session_state.pop('bt',None)
    st.session_state.pop('price_failure',None)
    with st.spinner('価格取得・判定中'):
        progress=st.empty()
        data,fail,diagnostics=acquire(yf,benchmark,fetch_sectors,list(base.ticker),asof-timedelta(days=900),asof+timedelta(days=1),expected,sessions,stock_retries,progress.write,individual_only=individual_only)
        progress.empty()
        m=data.get(benchmark)
        if m is None:
            st.session_state['price_failure']=(key,diagnostics)
        else:
            st.session_state['price_diagnostics']=diagnostics
            table,details,scan_notes=scan(base,data,benchmark,windows,min_rr,sessions,strict,liquidity,range_only)
            st.session_state['result']=(key,data,fail,table,details,scan_notes)
if 'price_failure' in st.session_state and st.session_state['price_failure'][0]==key:
    log=pd.DataFrame(st.session_state['price_failure'][1])
    st.error(f'市場ETF {benchmark} の有効なデータが取得できません。RSを誤計算しないため分析を中止しました。')
    st.write(f'予定最新確定日：{expected.date()}｜yfinance {yf.__version__}')
    st.dataframe(log,hide_index=True,use_container_width=True)
    consultation(st,'取得エラー相談用コピー',f'【BOX & RS {VERSION} 取得エラー相談】\n{region} / 期待日 {expected.date()} / yfinance {yf.__version__} / pandas {pd.__version__} / 個別取得 {individual_only}\n'+log.to_csv(index=False))
    st.download_button('取得診断CSVを保存',csv_bytes(log),'price_diagnostics.csv',mime='text/csv')
    st.info('一時的な取得失敗なら上の一括分析ボタンを再度押してください。日付不一致の場合は取引日を確認してください。失敗データはキャッシュしていません。')
    st.stop()
if 'result' not in st.session_state or st.session_state['result'][0]!=key: st.stop()
_,data,fail,table,details,scan_notes=st.session_state['result']; m=data[benchmark]
with st.expander('株価取得診断（取得方法・失敗理由）'):
    diag=pd.DataFrame(st.session_state.get('price_diagnostics',[]))
    st.dataframe(diag,hide_index=True,use_container_width=True)
    st.download_button('取得診断CSV',csv_bytes(diag),'price_diagnostics.csv')
    consultation(st,'取得診断の相談用コピー',f'【BOX & RS {VERSION} 取得診断】\n{region}｜{expected.date()}｜yfinance {yf.__version__}\n'+diag.to_csv(index=False))
st.header('1. 市場と全セクター')
state=market_state(m,sessions); regime,range_ok=market_context(m,sessions); st.subheader(regime)
st.write('従来の簡易市場判定：'+state)
market_ok=range_ok or (not range_only and regime=='第2候補・上昇')
st.success('市場環境条件成立（個別株条件は別途確認）') if market_ok else st.warning('市場環境条件未成立：形状・反発の監視のみ')
st.caption('確定週30週線・日足の状態と、4週前までの13週上昇率5%以上などで第3候補を推定。第1/3の厳密な識別ではありません。')
sectorrows=[]
for t,n in sectors.items():
    if t not in data or len(data[t])<64: sectorrows.append(dict(ETF=t,業種=n,状態='取得不足' if t in fetch_sectors else '動作確認モード・未要求')); continue
    d=data[t]; r=d.Close.pct_change(); mr=m.Close.pct_change().reindex(d.index); mask=mr.tail(63)<=-.01
    sectorrows.append(dict(ETF=t,業種=n,状態=market_state(d,sessions),RS5=aligned_return(d,m,5),RS20=aligned_return(d,m,20),RS63=aligned_return(d,m,63),下落耐性pt=(r.tail(63)[mask]-mr.tail(63)[mask]).mean()*100,市場下落日数=int(mask.sum())))
sect=pd.DataFrame(sectorrows).sort_values('RS20',ascending=False) if any('RS20' in r for r in sectorrows) else pd.DataFrame(sectorrows)
if '下落耐性pt' in sect:
    sect['下落耐性順位']=sect['下落耐性pt'].rank(method='min',ascending=False).astype('Int64')
    sect['長期強・短期弱']=(sect.RS63>0)&(sect.RS5<0)
    order=st.radio('セクター表示順',['下落耐性順','20日RS順'],horizontal=True)
    if order=='下落耐性順': sect=sect.sort_values('下落耐性pt',ascending=False)
st.dataframe(sect.round(2),hide_index=True,use_container_width=True)
consultation(st,'市場・業種の相談用コピー',f'BOX & RS {VERSION}｜{region}｜{expected.date()}｜{regime}｜従来判定 {state}｜市場条件 {market_ok}\n'+sect.round(3).to_csv(index=False))
st.header('2. 初心者向け・下限反発ランキング')
counts=scan_notes['区分'].value_counts().to_dict()
summary=f'要求 {len(base)} / 価格取得 {sum(t in data for t in base.ticker)} / 通常分析 {counts.get("通常分析",0)} / 参考分析 {counts.get("参考分析",0)} / 価格未取得 {counts.get("価格未取得",0)} / 形状計算不可 {counts.get("形状計算不可",0)}'
st.write(summary)
st.caption('形状点は勝率ではありません。参考分析は順位を付けず、売買研究条件も成立させません。')
errors=pd.DataFrame(list(fail.items()),columns=['ticker','理由'])
report=(f'【BOX & RS {VERSION} 分析診断相談】\n{region}｜基準日 {asof}｜予定確定日 {expected.date()}｜yfinance {yf.__version__}｜pandas {pd.__version__}\n{source}｜個別取得 {individual_only}｜期間 {windows}｜最低売買代金 {liquidity}\n{summary}\n【銘柄別診断】\n'+scan_notes.to_csv(index=False)+'\n【最終取得失敗】\n'+errors.to_csv(index=False))
consultation(st,'分析診断の相談用コピー（エラー時も利用可能）',report)
with st.expander('銘柄別の分析診断',expanded=table.empty): st.dataframe(scan_notes,hide_index=True,use_container_width=True)
if table.empty:
    st.error('ボックスを計算できる銘柄がありません。上の相談文をコピーしてください。')
    st.info('価格未取得が多い場合は、2銘柄の動作確認モードと個別取得を試してください。形状計算不可は診断の理由をご確認ください。')
    st.download_button('診断ZIP（分析できない場合も保存可能）',zip_data({'analysis_diagnostics.csv':csv_bytes(scan_notes),'price_diagnostics.csv':csv_bytes(diag),'failures.csv':csv_bytes(errors),'consultation.txt':report}),f'box_rs_diagnostics_{expected.date()}.zip',mime='application/zip')
    st.stop()
watch=table[table.eligible & (table.timing_priority>0)].copy()
strong_watch=watch[watch.strength_ok]
confirmed=watch[watch.timing_priority==4]; early=watch[watch.timing_priority==3]; near=watch[watch.timing_priority.isin([1,2])]
c1,c2,c3,c4=st.columns(4); c1.metric('研究条件成立',int(table.signal.sum())); c2.metric('反発確認候補',len(confirmed)); c3.metric('反発兆候',len(early)); c4.metric('下限監視',len(near))
st.caption(f'下限監視・反発候補のうち強さ条件成立：{len(strong_watch)}銘柄。反発確認候補は研究条件成立と同義ではありません。各件数は通常分析のみ。')
view=table[['rank','ticker','name','sector','analysis_class','status','signal','kind','window','close','lower','upper','position','width_pct','rs20','rs63','sector_rs20','strength_ok','down_resist','pressure_count','rr','score']].copy()
view.columns=['順位','コード','銘柄名','ETF','分析区分','現在の状況','研究条件成立','ボックス型','期間','終値','下限','上限','位置%','幅%','対市場RS20%','対市場RS63%','対業種RS20%','強さ条件成立','下落耐性pt','圧力兆候数/4','利益損失比','独自点']
normal=view[view['分析区分']=='通常分析']; reference=view[view['分析区分']=='参考分析']
if normal.empty: st.warning('通常ランキング対象なし。以下は比較不足・流動性不足の参考分析です。')
else:
    choice=st.radio('ランキング表示',['強い株の下限反発・接近候補（優先）','下限反発・接近候補すべて','全通常分析','反発確認候補のみ','研究条件成立のみ'],horizontal=False)
    ids=strong_watch.ticker if choice.startswith('強い株') else watch.ticker if choice.startswith('下限') else confirmed.ticker if choice.startswith('反発確認') else table.loc[table.signal,'ticker'] if choice.startswith('研究条件') else table.ticker
    shown=normal[normal['コード'].isin(ids)].head(top)
    if shown.empty: st.info('この表示条件に該当する銘柄はありません。「下限反発・接近候補すべて」または「全通常分析」に切り替えると他の銘柄を確認できます。')
    st.dataframe(shown.round(2),hide_index=True,use_container_width=True)
    consultation(st,'下限反発ランキング相談用コピー',f'【BOX & RS {VERSION} 下限反発探索】\n{region}｜{expected.date()}｜{regime}｜市場条件 {market_ok}｜{choice}\n{summary}\n'+shown.round(3).to_csv(index=False))
if not reference.empty:
    st.subheader('参考分析（順位なし・売買研究条件未成立）')
    st.dataframe(reference.head(top).round(2),hide_index=True,use_container_width=True)
consultation(st,'ランキング相談用コピー（上位・参考）',f'BOX & RS {VERSION}｜{expected.date()}｜{source}\n{summary}\n【通常】\n'+normal.head(top).round(3).to_csv(index=False)+'\n【参考】\n'+reference.head(top).round(3).to_csv(index=False))
st.header('3. 個別株の詳しい分析')
t=st.selectbox('銘柄選択',table.ticker.tolist(),format_func=lambda t:f'{t} {table.loc[table.ticker==t,"name"].iloc[0]}'); a=table[table.ticker==t].iloc[0].to_dict(); d=data[t]
st.subheader(f'{a["name"]}｜{a["status"]}')
st.write(f'市場：{a["regime"]}｜形状：{a["kind"]}｜形状成立：{a["valid"]}｜ボックス推定最終日：{a["fit_date"]}')
st.caption('下限の価格帯は直近3日より前のデータで推定。直近3日で支持線を下抜けた場合は警戒。傾きモデルは日ごとに線を延長します。')
c1,c2=st.columns(2); c1.metric('現在の位置（0=下限、100=上限）',f'{a["position"]:.1f}%'); c2.metric('ボックス幅',f'{a["width_pct"]:.2f}%')
c1.metric('支持線候補',f'{a["lower"]:,.2f}'); c2.metric('抵抗線候補',f'{a["upper"]:,.2f}')
c1.metric('利益確保仮説',f'{a["target"]:,.2f}'); c2.metric('損切り仮説',f'{a["stop"]:,.2f}')
checks=pd.DataFrame([('直近3日で下限帯に接触',a['touched']),('固定支持線の重大な割れなし',not a['support_broken'] and a['position']>=0),('安値切り上がり',a['higher_low']),('陽線・高値圏引け',a['bullish']),('価格反発確認',a['confirmed']),('CMF20の3日改善',a['cmf3']>0),('OBV20の3日改善',a['obv3']>0),('下落日に出来高減少（直近5日）',a['dry_volume']),('上昇日RVOL1倍以上',a['up_volume']),('市場・業種RSと下落耐性条件',a['strength_ok']),('市場環境条件',a['regime_ok'])],columns=['確認項目','成立'])
st.dataframe(checks,hide_index=True,use_container_width=True)
st.write(f'CMF20 {a["cmf"]:.3f}（3日差 {a["cmf3"]:+.3f}）｜OBV20 {a["obv20"]:.2f}%（3日差 {a["obv3"]:+.2f}pt）｜RVOL {a["rvol"]:.2f}倍')
st.write('研究条件成立' if a['signal'] else '研究条件未成立・監視のみ'); st.write(a['warning']); st.caption('決算・ニュース・実際の注文価格は未確認。調整株価と実際の取引価格の差に注意。')
st.plotly_chart(chart(d,a),use_container_width=True)
st.caption('配当・分割調整価格。上下限は直近3日より前に推定。水色部分の3日間は判定のみ。OBV20は20日符号付き出来高／20日総出来高（%）で、従来版OBV変化率とは別指標。')
rsfig=go.Figure()
for ref,label in [(m,'対市場RS'),(data.get(a['sector']),'対業種RS')]:
    if ref is None: continue
    z=(d.Close/ref.Close.reindex(d.index)).tail(90).dropna()
    if not z.empty: rsfig.add_trace(go.Scatter(x=z.index,y=z/z.iloc[0]*100,name=label))
rsfig.update_layout(template='plotly_white',height=300,title='相対強さ（期間初=100）'); st.plotly_chart(rsfig,use_container_width=True)
st.dataframe(pd.DataFrame(details[t]).drop(columns=['ls','hs']).round(3),hide_index=True,use_container_width=True)
w=weekly(d,sessions); wfig=go.Figure(); wfig.add_trace(go.Candlestick(x=w.index[-65:],open=w.Open.tail(65),high=w.High.tail(65),low=w.Low.tail(65),close=w.Close.tail(65),increasing_line_color='red',decreasing_line_color='green',name='確定週足')); wfig.add_trace(go.Scatter(x=w.index[-65:],y=w.Close.rolling(30).mean().tail(65),name='30週線')); wfig.update_layout(template='plotly_white',height=330,xaxis_rangeslider_visible=False); st.plotly_chart(wfig,use_container_width=True)
with st.expander('直近10営業日の反発段階・日々の変化',expanded=True):
    history=[]
    for day in d.index[-10:]:
        try:
            sec=data.get(a['sector']); h,_=analyze(d.loc[:day],m.loc[:day],sec.loc[:day] if sec is not None else None,windows,min_rr,sessions,strict,range_only=range_only)
            history.append({k:h[k] for k in ['date','close','status','kind','lower','upper','position','cmf','cmf3','obv20','obv3','rvol','rr','regime','signal']})
        except (ValueError,IndexError) as e: history.append(dict(date=str(day.date()),status=str(e)))
    hist=pd.DataFrame(history); st.dataframe(hist.round(3),hide_index=True,use_container_width=True)
    st.caption('各日の時点の情報で再計算。日によって選ぶボックス期間が異なる場合があります。流動性はこの参考履歴には未反映。')
    consultation(st,'直近10日・反発段階の相談用コピー',f'【BOX & RS {VERSION} 反発段階履歴】\n{region}｜{t} {a["name"]}\n'+hist.round(3).to_csv(index=False))
consultation(st,'個別株相談用コピー',f'【BOX & RS {VERSION} 個別相談】\n{region}｜{expected.date()}\n'+pd.Series(a).to_string()+'\n【期間別ボックス】\n'+pd.DataFrame(details[t]).round(4).to_csv(index=False))
st.header('4. 週間バックテスト（選択銘柄）')
st.caption('シグナル翌営業日始値、固定利確・損切り、同日両到達は損切り優先。個別銘柄・資金配分なし。決算回避、税、為替は未実装。')
btkey=(key,t,str(bt_start),cost,hold)
if not a['eligible']: st.warning('比較不足または流動性不足のため、売買検証は無効です。')
if st.button('選択銘柄の過去売買を検証',disabled=not a['eligible']):
    with st.spinner('過去の各日を順番に検証中'):
        trades,openpos=backtest(d,m,data.get(a['sector']),bt_start,asof,windows,min_rr,cost,hold,sessions,strict,range_only,liquidity)
        st.session_state['bt']=(btkey,trades,openpos)
trades=None; weekly_result=None
if 'bt' in st.session_state and st.session_state['bt'][0]==btkey:
    _,trades,openpos=st.session_state['bt']; st.write(f'決済済み {len(trades)} 件／未決済 {int(openpos is not None)} 件')
    if not trades.empty:
        ret=trades.return_pct; st.write(f'勝率 {(ret>0).mean():.1%}｜平均 {ret.mean():.2f}%｜連続全額再投資の仮定 {(np.prod(1+ret/100)-1)*100:.2f}%')
        trades['week']=pd.to_datetime(trades.exit_date).dt.to_period('W-FRI').astype(str); weekly_result=trades.groupby('week').return_pct.agg(件数='size',平均損益率='mean',合計損益率='sum').reset_index(); st.dataframe(weekly_result.round(3)); st.dataframe(trades.round(3))
    else: st.info('決済済み取引なし。条件を無理に緩めないでください。')
    if openpos: st.write('未決済ポジション（確定利益に含めない）',openpos)
    consultation(st,'週間バックテスト相談用コピー',f'【BOX & RS {VERSION} バックテスト】\n{t}｜{bt_start}〜{asof}｜片道 {cost}bp｜保有上限 {hold}日\n決済 {len(trades)}件｜未決済 {openpos}\n'+trades.to_csv(index=False))
st.header('5. 全データ出力')
errors=pd.DataFrame(list(fail.items()),columns=['ticker','理由']); st.dataframe(errors,hide_index=True)
files={'analysis_diagnostics.csv':csv_bytes(scan_notes),'consultation.txt':report,'price_diagnostics.csv':csv_bytes(diag),'ranking.csv':csv_bytes(table),'sectors.csv':csv_bytes(sect),'failures.csv':csv_bytes(errors),'selected_box_windows.csv':csv_bytes(pd.DataFrame(details[t])),'rebound_history.csv':csv_bytes(hist),'lower_rebound_candidates.csv':csv_bytes(watch),'summary.txt':f'BOX & RS {VERSION}\n{region} {expected.date()}\n{source}\n{state}\n{a["name"]}\n'+pd.Series(a).to_string()}
if trades is not None: files['trades.csv']=csv_bytes(trades)
if weekly_result is not None: files['weekly.csv']=csv_bytes(weekly_result)
st.download_button('全結果ZIP（相談・保存用）',zip_data(files),f'box_rs_110_{region}_{expected.date()}.zip',mime='application/zip')
st.download_button('ランキングCSV',csv_bytes(table),'ranking.csv',mime='text/csv')
