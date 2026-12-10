"""Single entry point for Streamlit: market → sectors → selected strategy."""
from datetime import timedelta
from pathlib import Path
from io import BytesIO
import zipfile
import json
import pandas as pd
import numpy as np
import streamlit as st
import yfinance as yf
import pandas_market_calendars as mcal
import plotly.graph_objects as go
import stage670 as old
from price_data import acquire, individual
from copy_ui import consultation
from unified_core import VERSION,STAGE,WAIT,BOX,overview,stock_row,COLS

from beginner710 import label, box_ranking, sample_breadth, read_prior, compare_frames

BASE=Path(__file__).parent

def csv_bytes(df):return df.to_csv(index=False).encode('utf-8-sig')

def saved_prices(payload, symbols=None):
    # Only read named CSV members; never extract arbitrary ZIP paths.
    result={}; members=None
    with zipfile.ZipFile(BytesIO(payload)) as f:
        for i in f.infolist():
            if i.file_size>180_000_000:raise ValueError('ZIP内ファイルが大きすぎます')
            if i.filename.startswith(('品質確認/市場業種_採用時/','品質確認/個別_採用時/')) and i.filename.endswith('.csv'):
                t=Path(i.filename).stem
                if symbols is None or t in symbols:
                    z=pd.read_csv(f.open(i),index_col=0,parse_dates=True);result[t]=old.clean(z,t)
        if '補助指標日足252日.csv' in f.namelist() and symbols:
            for chunk in pd.read_csv(f.open('補助指標日足252日.csv'),chunksize=50000,dtype={'銘柄':str}):
                chunk=chunk[chunk['銘柄'].isin(symbols)]
                for t,g in chunk.groupby('銘柄'):
                    z=old.clean(g.drop_duplicates('日付').set_index('日付'),t)
                    if t not in result:result[t]=z
                    else:result[t]=pd.concat([z,result[t]]).loc[lambda a:~a.index.duplicated(keep='last')].sort_index()
        if '個別全銘柄.csv' in f.namelist():
            q=pd.read_csv(f.open('個別全銘柄.csv'),dtype={'銘柄':str});members=q[['銘柄','名称','ETF']].rename(columns={'銘柄':'ticker','名称':'name','ETF':'sector'}).drop_duplicates('ticker')
    return result,members

def format_report(m,sects,tab=None,notes='',button=2,next_step='03番で探索方針を確認'):
    report=f'【統合 Stage & BOX v{VERSION}｜研究用・自動売買なし】\n操作: {label(button)}\n次の操作（参考）: {next_step}\n'+ '\n'.join(f'{k}: {v}' for k,v in m.items())+'\n'+notes+'\n【市場→業種】\n'+sects.round(3).to_csv(index=False)
    if tab is not None:report+='\n【個別候補・監視】\n'+tab.round(3).to_csv(index=False)
    return report+'\n相談：市場判定・業種の強さ・探索方針・警戒条件を確認してください。標準と補助を区別し、不足データも指摘してください。'

def bundle(files):
    b=BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as f:
        for k,v in files.items():f.writestr(k,v)
    return b.getvalue()

st.set_page_config(page_title='Stage & BOX v7.1.0',layout='wide')
st.title('Stage & BOX v7.1.0')
st.caption('先人の理論を優先する統合研究版｜日米対応｜自動発注なし')
st.caption('基本操作：01 → 02 → 03 → 必要時04 → 05 → 06・07。番号は機能に固定しています。')
st.info('市場 → 全セクター → 探索方針 → 個別株の順に判断します。第3ステージの下限反発は標準戦略ではなく、任意の補助研究です。')
region=st.radio('市場',['日本株','米国株'],horizontal=True); japan=region=='日本株'; sectors=old.JP if japan else old.US; bench='1306.T' if japan else 'SPY'
zone='Asia/Tokyo' if japan else 'America/New_York'; now=pd.Timestamp.now(tz=zone); today=now.tz_localize(None).normalize()
cal=mcal.get_calendar('JPX' if japan else 'NYSE')
# Schedule includes future sessions to identify truly completed weeks.
sc0=cal.schedule((today-pd.DateOffset(years=6)).date(),(today+pd.Timedelta(days=14)).date());sc0.index=pd.DatetimeIndex(sc0.index).tz_localize(None).normalize()
if japan:
    idx=sc0.index>=pd.Timestamp('2024-11-05');sc0.loc[idx,'market_close']=(sc0.index[idx]+pd.Timedelta(hours=15,minutes=30)).tz_localize(zone).tz_convert('UTC')
closed=sc0.index[sc0.market_close+pd.Timedelta(minutes=20)<=now]; latest=closed[-1]
asof=st.date_input('分析基準日（確定日足）',value=latest.date(),min_value=(latest-pd.DateOffset(years=2)).date(),max_value=latest.date(),key='date_'+region)
day=closed[closed<=pd.Timestamp(asof)][-1];sc=sc0.loc[day-pd.DateOffset(years=3):day+pd.Timedelta(days=10)];sessions=sc.index
st.caption(f'予定最新確定日：{day.date()}｜週足は取引所カレンダーに基づく確定週のみ。')
source=st.radio('データ源',['ライブ株価取得','以前のv6.7.0分析結果ZIP（参考再検証）'],horizontal=False)
upload=st.file_uploader('daily670分析結果ZIP',type=['zip']) if source.startswith('以前') else None
payload=upload.getvalue() if upload else None
import hashlib
identity=(region,str(day.date()),source,hashlib.sha256(payload).hexdigest() if payload else '')
if st.session_state.get('identity')!=identity:
    for k in ['snapshot','stock_result','aux','identity']:st.session_state.pop(k,None)
    st.session_state['identity']=identity
st.subheader('1. 市場・全セクターを確認')
if st.button(label(1),type='primary'):
    st.session_state.pop('stock_result',None);st.session_state['aux']=False
    try:
        if source.startswith('以前'):
            if not payload:raise ValueError('保存したZIPを選んでください')
            data,members=saved_prices(payload);fail={};diag=[]
            data={t:d.loc[:day] for t,d in data.items() if t in [bench,*sectors]}
        else:
            progress=st.empty(); data,fail,diag=acquire(yf,bench,list(sectors),[],(day-pd.DateOffset(years=3)).date(),(day+pd.Timedelta(days=1)).date(),day,sessions,progress=progress.write);progress.empty();members=None
        st.session_state['snapshot']=(data,members,fail,diag)
    except Exception as e:st.session_state['snapshot']=({},None,{'市場':str(e)},[])
if 'snapshot' not in st.session_state:st.stop()
data,members,fail,diag=st.session_state['snapshot']
from unified_core import quality
bad=[t for t in sectors if quality(data.get(t),sessions,day)]
if bad and not payload and bench in data:
    st.caption('品質不足業種：'+ '、'.join(bad)+'。再取得しても不足なら保留します。')
    if st.button(label(13)):
        data=data.copy();fail=fail.copy();diag=list(diag)
        for t in bad[:6]:
            d=individual(yf,t,(day-pd.DateOffset(years=3)).date(),(day+pd.Timedelta(days=1)).date(),day,sessions,diag)
            if d is not None and not quality(d,sessions,day):data[t]=d;fail.pop(t,None)
            else:fail[t]=quality(d,sessions,day) if d is not None else '個別再取得失敗'
            if d is None and diag and any(x in str(diag[-1]).lower() for x in ('ratelimit','too many requests','429')):break
        st.session_state['snapshot']=(data,members,fail,diag);st.session_state.pop('stock_result',None);st.session_state['aux']=False;st.rerun()
try:m,sect,infos=overview(data,bench,sectors,sc,day,st.session_state.get('aux',False))
except Exception as e:
    m={'基準日':str(day.date()),'標準':WAIT,'現在の探索':WAIT,'理由':f'計算失敗: {e}'};sect=pd.DataFrame();infos={}
m['データ源']=source
if source.startswith('以前'):m['注意']='保存データ・独立照合なし・過去時点の参考。構成銘柄の生存者バイアスあり。'
left,right=st.columns(2);left.metric('市場ステージ',m.get('ステージ','判定保留'));right.metric('標準戦略',m['標準'])
st.write(m['理由'])
checks=['週足第2条件','日足終値が30週線超','30週線20営業日前比上昇','日足警戒なし','市場日足急落なし','12週支持参考維持','業種取得率80%以上','標準適格業種あり','補助適格業種あり','補助30週線95%以上']
st.write('初心者向け・市場の条件を一つずつ確認')
st.dataframe(pd.DataFrame([{'条件':c,'状態':('成立' if m[c] else '未成立') if c in m else '判定不足'} for c in checks]),hide_index=True,use_container_width=True)
st.dataframe(pd.DataFrame([m]).T.rename(columns={0:'値'}),use_container_width=True)
if bench in infos:
    x=infos[bench][0];st.line_chart(x[['Close','MA30']].tail(252))
with st.expander('取得診断（取得失敗も相談できます）'):
    st.write(fail);st.dataframe(pd.DataFrame(diag),hide_index=True);consultation(st,label(10),label(10)+'\n'+str(m)+'\n'+str(fail)+'\n'+pd.DataFrame(diag).to_csv(index=False))
st.subheader('2. 全セクターの強さ')
st.caption('63日RSを中心に表示。5/20日は短期、126/252日は長期。RSは市場との価格比率の変化。下落耐性は市場が1%以上下げた日における平均騰落差。')
st.dataframe(sect.round(2),hide_index=True,use_container_width=True)
if 'RS63' in sect:st.bar_chart(sect.set_index('業種')['RS63'])
consultation(st,label(2),format_report(m,sect,notes=str(fail),button=2))
st.caption('参考RSは短期の価格連続性のみ確認した値で、正式順位・適格業種には加えません。')
if len(closed[closed<day]):
    sb=sample_breadth(data,list(sectors),day,closed[closed<day][-1]);st.write('業種ETFの日次騰落（市場の広がりの参考・全上場銘柄ではない）');st.dataframe(pd.DataFrame([sb]),hide_index=True)
prior_zip=st.file_uploader('任意：前回の分析結果ZIP（09番で保存したもの）',type=['zip'],key='compare710')
prior=None; sector_change=pd.DataFrame(); stock_change=pd.DataFrame()
if prior_zip:
    try:
        prior=read_prior(prior_zip.getvalue(),bench,day,source);prev,ps,pt=prior
        st.caption(f'比較日：{prev.date()} → {day.date()}。前営業日以外の比較も可。版・探索母集団・ボックス再推定の差に注意。')
        sector_change=compare_frames(sect,ps,'ETF',['RS5','RS20','RS63'],['業種','品質','ステージ']);st.write('業種RS・前回との差（ポイント）');st.dataframe(sector_change.round(3),hide_index=True)
        if not sector_change.empty:consultation(st,label(12),label(12)+f'\n{prev.date()} → {day.date()}\n業種RS差（pt）\n'+sector_change.round(3).to_csv(index=False))
    except Exception as e:st.warning(f'前回比較不可: {e}')
st.subheader('3. 探索方針（標準を優先）')
st.write('第1候補：底固めを監視／第2候補：強い業種・上昇銘柄の押し目と突破／第3候補：標準は静観／第4候補：静観。')
if 'ステージ3' in m.get('ステージ',''):
    if st.session_state.get('aux',False):
        if st.button(label(11)):
            st.session_state['aux']=False;st.session_state.pop('stock_result',None);st.rerun()
    else:
        if st.button(label(4)):
            st.session_state['aux']=True;st.session_state.pop('stock_result',None);st.rerun()
    st.caption('任意の補助モードです。市場急落・支持崩壊・データ不足時は有効化しても静観。標準判定は上書きしません。')
mode=m['現在の探索'];st.write('現在の探索：**'+mode+'**')
consultation(st,label(3),format_report(m,sect,button=3,next_step='静観を維持。第3候補で任意研究の場合のみ04番。' if mode==WAIT else '05番で個別株を分析'))
if mode==WAIT:
    st.warning('新規候補を出しません。市場とセクターの監視、相談用コピー、データ保存のみ。')
    st.download_button(label(9),bundle({'市場相談.txt':format_report(m,sect),'市場.csv':csv_bytes(pd.DataFrame([m])),'セクター.csv':csv_bytes(sect),'取得診断.csv':csv_bytes(pd.DataFrame(diag))}),f'stagebox710_{region}_{day.date()}.zip')
    st.stop()
st.subheader('4. 選択された戦略で個別株を探索')
col='標準業種条件' if mode==STAGE else '補助業種条件'; eligible=sect.loc[sect[col].eq(True),'ETF'].tolist()
selected=st.multiselect('探索業種（条件成立業種から選択）',eligible,default=eligible,format_func=lambda t:sectors[t])
base=pd.read_csv(BASE/('japan_watchlist.csv' if japan else 'us_watchlist.csv'),dtype=str)
options=['登録銘柄','公式ETF保有一覧／日本はJPX代替あり','CSV銘柄一覧'] if not payload else ['保存ZIP内の銘柄','登録銘柄']
universe=st.radio('探索範囲',options); custom=st.file_uploader('ticker,name,sector のCSV',type=['csv'],key='univ') if universe=='CSV銘柄一覧' else None
limit=st.slider('1業種の最大探索数',5,50,20,5);top=st.slider('表示・相談コピー件数',20,100,20,10)
runkey=(mode,tuple(selected),universe,limit,hashlib.sha256(custom.getvalue()).hexdigest() if custom else '')
if st.button(label(5),type='primary'):
    st.session_state.pop('stock_result',None)
    notes=[]; errors=[]
    try:
        if universe.startswith('保存'):
            if members is None:raise ValueError('ZIPに銘柄一覧がありません')
            base=members;notes.append('保存時点の銘柄一覧。')
        elif universe.startswith('公式'):
            frames=[]
            for t in selected:
                try:
                    r=old.members_for(region,t); a=r['members'].head(limit)[['銘柄','名称']].rename(columns={'銘柄':'ticker','名称':'name'});a['sector']=t;frames.append(a);notes.append(f'{t}: {r["source"]} / 一覧日 {r["day"]} / {r["note"]}')
                except Exception as e:errors.append(f'{t}: {e}')
            base=pd.concat(frames,ignore_index=True) if frames else base.iloc[:0]
        elif universe=='CSV銘柄一覧':
            if custom is None:raise ValueError('CSVを選択してください')
            base=pd.read_csv(custom,dtype=str)[['ticker','name','sector']];notes.append('利用者指定所属・未照合')
        else:notes.append('同梱代表銘柄。全上場銘柄ではありません。')
        base=base.dropna(subset=['ticker','sector']).copy();base['ticker']=base.ticker.str.strip().str.upper();base['sector']=base.sector.str.strip().str.upper();base=base[base.sector.isin(selected)&base.ticker.str.fullmatch(r'[A-Z0-9.\-]+')];base=base.drop_duplicates('ticker').groupby('sector',group_keys=False).head(limit)
        if base.empty:raise ValueError('対象銘柄なし')
        if payload:stocks,_=saved_prices(payload,set(base.ticker)); sf={};sd=[]
        else:
            progress=st.empty(); stocks,sf,sd=acquire(yf,bench,[],list(base.ticker),(day-pd.DateOffset(years=3)).date(),(day+pd.Timedelta(days=1)).date(),day,sessions,progress=progress.write);progress.empty()
            if bench not in stocks:raise ValueError('個別探索時に市場データ再取得失敗。市場分析から再実行してください。')
            left=data[bench].Close.tail(20);right=stocks[bench].Close.reindex(left.index)
            if right.isna().any() or ((right/left-1).abs()>0.0005).any():raise ValueError('市場データが初回取得と一致しません。市場分析から再実行してください。')
        rows=[]; mapsec=sect.set_index('ETF').to_dict('index'); bar=st.progress(0.)
        for i,r in enumerate(base.itertuples(index=False)):
            try:rows.append(stock_row(r.ticker,r.name,r.sector,stocks.get(r.ticker),data[bench],data[r.sector],sc,day,mode,mapsec[r.sector]))
            except Exception as e:rows.append({'銘柄':r.ticker,'名称':r.name,'ETF':r.sector,'標準候補':'なし','補助候補':'なし','品質':f'計算失敗: {e}'})
            bar.progress((i+1)/len(base))
        bar.empty();tab=pd.DataFrame(rows);c='標準候補' if mode==STAGE else '補助候補';tab['候補成立']=tab[c].ne('なし');sort=['候補成立']+(['反発段階'] if mode==BOX and '反発段階' in tab else [])+(['対市場RS63'] if '対市場RS63' in tab else []);tab=tab.sort_values(sort,ascending=False)
        st.session_state['stock_result']=(runkey,tab,stocks,notes,errors+list(sf.items()),sd)
    except Exception as e:st.session_state['stock_result']=(runkey,pd.DataFrame(),{},notes,errors+[str(e)],[])
if 'stock_result' not in st.session_state or st.session_state['stock_result'][0]!=runkey:st.stop()
_,tab,stocks,notes,errors,sd=st.session_state['stock_result']
st.caption(f'探索元：{universe}｜計算行数 {len(tab)}｜候補成立 {int(tab["候補成立"].sum()) if "候補成立" in tab else 0}｜欠損や条件不足を候補にしません。')
box_tab=box_ranking(tab)
report=format_report(m,sect,tab.head(top),str(notes)+'\n'+str(errors),button=6,next_step='07番で反発状況を確認、08番で個別相談、09番で保存');consultation(st,label(6),report)
if not tab.empty:
    valid=tab[tab['候補成立']];st.write('研究条件成立');st.dataframe(valid.head(top).round(2),hide_index=True,use_container_width=True)
    if valid.empty:st.info('条件成立銘柄なし。無理に候補を作りません。')
    with st.expander('監視・除外を含む全銘柄',expanded=valid.empty):
        st.dataframe(tab.round(2),hide_index=True,use_container_width=True)
    st.subheader('ボックス下限・反発状況ランキング（研究専用）')
    st.caption('4=反発確認候補、3=反発兆候、2=売り圧力減少候補、1=下限接近。0は中央・上限・警戒など。段階は買い条件ではありません。警戒・下降・判定不足を分離。')
    if not box_tab.empty:
        viewcols=['銘柄','名称','監視区分','反発段階','終値','下限','上限','下限距離%','位置%','利益損失比','CMF20','OBV20正規化%','RVOL20','標準候補','補助候補']
        st.dataframe(box_tab[viewcols].head(top).round(3),hide_index=True,use_container_width=True)
        consultation(st,label(7),format_report(m,sect,box_tab.head(top),str(notes)+'\nボックス監視順位（候補成立とは別）',button=7,next_step='08番で気になる銘柄を相談、または09番で保存'))
    if len(closed[closed<day]):
        breadth=sample_breadth(stocks,tab.銘柄.tolist(),day,closed[closed<day][-1]);st.write('探索対象の日次騰落（全市場の騰落数ではありません）');st.dataframe(pd.DataFrame([breadth]),hide_index=True)
    if prior is not None:
        prev,ps,pt=prior;stock_change=compare_frames(tab,pt,'銘柄',['反発段階','位置%','下限','上限','CMF20','OBV20正規化%'],['名称','反発状態','期間','ボックス形','算定基準日','品質'])
        if not stock_change.empty:
            st.write('個別株・前回の反発段階との比較');st.caption('ボックスは日次再推定。段階差は同じ固定ボックスでの進展を保証しません。');st.dataframe(stock_change.round(3),hide_index=True)
            consultation(st,label(14),label(14)+f'\n{prev.date()} → {day.date()}\n個別反発段階比較・モデル変更に注意\n'+stock_change.head(top).round(3).to_csv(index=False))
    st.write('個別株詳細');t=st.selectbox('銘柄',tab.銘柄.tolist());q=tab.loc[tab.銘柄.eq(t)].iloc[0];st.dataframe(q.to_frame('値'))
    if t in stocks:
        d=stocks[t].loc[:day].tail(120);fig=go.Figure(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,increasing_line_color='#cf3030',decreasing_line_color='#16834b'))
        for n,color in [(20,'#ba8c28'),(50,'#387ca7'),(200,'#8062a3')]:fig.add_scatter(x=d.index,y=stocks[t].loc[:day].Close.rolling(n).mean().reindex(d.index),name=f'{n}日線',line_color=color)
        if q.get('ボックス成立')==True:
            for v in ['下限','上限']:fig.add_hline(y=q[v],annotation_text=v+'（基準日参考）',line_dash='dash')
        fig.update_layout(template='plotly_white',xaxis_rangeslider_visible=False,height=460);st.plotly_chart(fig,use_container_width=True)
    consultation(st,label(8),format_report(m,sect,q.to_frame().T,button=8,next_step='06番・07番で比較、09番で保存'))
else:st.error('分析銘柄なし。診断を確認してください。')
with st.expander('取得・分析診断'):
    st.write(notes);st.write(errors);st.dataframe(pd.DataFrame(sd))
st.download_button(label(9),bundle({'相談文.txt':report,'市場.csv':csv_bytes(pd.DataFrame([m])),'セクター.csv':csv_bytes(sect),'全銘柄.csv':csv_bytes(tab),'ボックス反発ランキング.csv':csv_bytes(box_tab),'前回業種比較.csv':csv_bytes(sector_change),'前回個別比較.csv':csv_bytes(stock_change),'取得診断.csv':csv_bytes(pd.DataFrame(sd)),'診断.txt':str(notes)+'\n'+str(errors)}),f'stagebox710_{region}_{day.date()}.zip')
