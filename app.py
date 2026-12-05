from pathlib import Path
import json, html, sqlite3
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analytics import FEATURES,filter_posts,aggregate,summarize,experiment,forecast,recommend

R=Path(__file__).resolve().parents[1]; D=R/'data'; O=R/'outputs'
st.set_page_config(page_title='SocialPulse Studio',page_icon='◈',layout='wide',initial_sidebar_state='expanded')
PALETTE=['#8B7CFF','#36D9CE','#F8B568','#EE78B5','#60A5FA','#A5E76B','#FF887C','#B4A5FC']
CATEGORIES=['Academic pressure','Social anxiety','Loneliness','Relationships','Procrastination','Career uncertainty','Friendship','College life']
COLORS=dict(zip(CATEGORIES,PALETTE))
st.markdown('''<style>

.stApp {background: radial-gradient(ellipse at 92% 0%,#25234c 0%,transparent 35%),#0b1020;color:#f0f3ff;}
[data-testid="stSidebar"] {background:#10172a;border-right:1px solid #29334d;}
.block-container{padding-top:2rem;padding-bottom:3rem;max-width:1540px;}
h1,h2,h3{letter-spacing:-.035em;font-family:Manrope,system-ui,sans-serif;}
[data-testid="stMetric"]{padding:18px 16px;background:linear-gradient(145deg,#1c2540,#141b30);border:1px solid #303b58;border-radius:17px;min-height:112px;}
[data-testid="stMetricValue"]{font-size:clamp(1.3rem,2.4vw,2.1rem);font-weight:750;letter-spacing:-.05em;}
[data-testid="stMetricLabel"]{color:#aebbd9;}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#303b58!important;border-radius:18px!important;}
.hero{padding:30px 30px 25px;border:1px solid #494477;border-radius:22px;background:linear-gradient(115deg,#23294b,#282044 68%,#14363f);margin-bottom:1.2rem;}
.hero h1{font-size:clamp(2rem,4vw,3.15rem);margin:.3rem 0 .5rem;color:#f7f5ff;line-height:1.05;}
.hero p{color:#c1cbe6;margin:0;max-width:780px;font-size:1rem;}
.eyebrow{font-size:.73rem;letter-spacing:.2em;font-weight:800;color:#a99bff;text-transform:uppercase;}
.brand{font-size:1.55rem;font-weight:800;letter-spacing:-.065em;color:#fff;margin:0;}
.brand span{color:#a698ff}.small{font-size:.8rem;color:#a8b5d4;}.status{display:inline-block;border:1px solid #5b5777;border-radius:30px;padding:6px 12px;color:#dfd7ff;font-size:.7rem;letter-spacing:.08em;}
.stButton button,.stDownloadButton button{border-radius:10px;font-weight:650;}.insight{border-left:3px solid #36d9ce;background:#142b37;border-radius:0 13px 13px 0;padding:16px 19px;margin:12px 0;color:#e1f5f4;}
[data-testid="stCaptionContainer"]{color:#a8b5d4;}hr{border-color:#28334e;}
</style>''',unsafe_allow_html=True)

@st.cache_data
def load():
    p=pd.read_csv(D/'content_metrics.csv',parse_dates=['date']); c=pd.read_csv(D/'audience_comments.csv').merge(pd.read_csv(O/'comment_predictions.csv'),on=['comment_id','post_id']).merge(p[['post_id','topic']],on='post_id'); a=pd.read_csv(D/'ab_test_results.csv'); tr=pd.read_csv(D/'keyword_trends.csv',parse_dates=['date']); hold=pd.read_csv(O/'nlp_holdout_predictions.csv'); plan=pd.read_csv(R/'content_series/content_plan.csv'); m=json.loads((O/'metrics.json').read_text()); return p,c,a,tr,hold,plan,m
@st.cache_resource
def models():
    return joblib.load(O/'virality_model.joblib'),joblib.load(O/'nlp_model.joblib')
p,c,a,tr,hold,plan,m=load(); vm,nlp=models()

def hero(k,title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(k)} · SOCIALPULSE STUDIO</div><h1>{html.escape(title)}</h1><p>{html.escape(desc)}</p></div>',unsafe_allow_html=True)
def insight(s): st.markdown('<div class="insight">'+html.escape(str(s))+'</div>',unsafe_allow_html=True)
def chart(fig,key,height=350):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(color='#dfe7ff',family='Arial'),colorway=PALETTE,height=height,margin=dict(l=8,r=12,t=25,b=15),legend=dict(orientation='h',yanchor='top',y=-0.22,xanchor='left',x=0),hoverlabel=dict(bgcolor='#202943',font_color='#f4f6ff'))
    fig.update_xaxes(gridcolor='#252f47',zerolinecolor='#33405f',automargin=True);fig.update_yaxes(gridcolor='#252f47',zerolinecolor='#33405f',automargin=True)
    if fig.layout.showlegend is not False and (len(fig.data)>1 or any(t.type=='pie' for t in fig.data)):
        extra=115 if len(fig.data)>4 else 70
        fig.update_layout(height=height+extra,margin=dict(l=8,r=16,t=20,b=extra))
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'scrollZoom':False},key=key)
def download(df,name,key):
    st.download_button('↓ Export CSV',df.to_csv(index=False).encode('utf-8'),file_name=name,mime='text/csv',key=key)
def table(df): st.dataframe(df,use_container_width=True,hide_index=True)
def fmt(v): return f'{v:,.0f}' if abs(v)>=1000 else f'{v:.0f}'
def metric_row(items):
    for col,(name,value) in zip(st.columns(len(items)),items): col.metric(name,value)
def bar(df,x,y,**kwargs): return px.bar(df,x=x,y=y,color_discrete_sequence=PALETTE,color_discrete_map=COLORS,**kwargs)

def rank_chart(df, value, label, axis_title, key, height=None, suffix=''):
    """Responsive ranked bars: categories already appear on the axis; no duplicate legend."""
    ranked=df.sort_values(value,ascending=False).copy()
    if ranked.empty:
        st.info('No observations available for this ranking.');return
    vals=ranked[value].astype(float)
    low=min(0.0,float(vals.min()));high=max(0.0,float(vals.max()));span=max(high-low,1.0)
    fig=go.Figure(go.Bar(
        x=vals,y=ranked[label],orientation='h',
        marker=dict(color=[COLORS.get(topic,PALETTE[0]) for topic in ranked['topic']],line=dict(width=0)),
        text=[f'{v:.1f}{suffix}' for v in vals],textposition='outside',cliponaxis=False,
        textfont=dict(size=12,color='#e9edff'),
        hovertemplate='%{y}<br>%{x:.2f}'+suffix+'<extra></extra>',showlegend=False))
    fig.update_layout(showlegend=False,bargap=.30,xaxis_title=axis_title,yaxis_title='')
    fig.update_yaxes(categoryorder='array',categoryarray=ranked[label].tolist(),autorange='reversed',showgrid=False,tickfont=dict(size=12))
    fig.update_xaxes(range=[low-(.22*span if low<0 else 0),high+.22*span])
    chart(fig,key,height or max(300,48*len(ranked)+70))


with st.sidebar:
    st.markdown('<div class="brand">◈ Social<span>Pulse</span></div><div class="small">STUDIO / ENGAGEMENT INTELLIGENCE</div>',unsafe_allow_html=True)
    st.markdown('---')
    page=st.radio('WORKSPACES',['Overview','Content Explorer','Virality Lab','Audience NLP','A/B Experiment','Trend Radar','Strategy Studio','Data & Validation'],label_visibility='visible')
    st.markdown('---');st.caption('GLOBAL CONTENT FILTERS')
    if st.button('Reset filters',use_container_width=True):
        for k in ['topics','duration','hooks','slots','dates']: st.session_state.pop(k,None)
        st.rerun()
    topics=st.multiselect('Topics',CATEGORIES,default=CATEGORIES,key='topics'); duration=st.multiselect('Duration (seconds)',[15,30,60],default=[15,30,60],key='duration');hooks=st.multiselect('Opening hook',['Visual','Text'],default=['Visual','Text'],key='hooks');slots=st.multiselect('Posting slot',['Morning','Evening'],default=['Morning','Evening'],key='slots'); dates=st.date_input('Post dates',value=(p.date.min().date(),p.date.max().date()),min_value=p.date.min().date(),max_value=p.date.max().date(),key='dates')
    st.markdown('---');st.markdown('<span class="status">● SIMULATION MODE</span>',unsafe_allow_html=True);st.caption('UNLOX major project · Prepared for Raeshma B. · v2.1')
fp=filter_posts(p,topics,duration,hooks,slots,dates); fc=c[c.post_id.isin(fp.post_id)];st.caption(f'ANALYTICS WORKSPACE  /  {len(fp):,} of {len(p):,} posts selected  •  Simulated evidence only')
if page in ['Overview','Content Explorer','Audience NLP','Strategy Studio'] and fp.empty:
    st.info('No posts match the selected filters. Reset or broaden your filters.');st.stop()

if page=='Overview':
    hero('01 / Command center','Understand what connects.','Explore performance, audience relatability and growth from one unified intelligence workspace.')
    k=aggregate(fp); metric_row([('Total views',f'{k["views"]:,}'),('Engagement / 100 views',f'{k["engagement"]:.2f}%'),('Followers gained',f'+{k["followers"]:,}'),('Save / share',f'{k["ratio"]:.2f}×'),('Relatable sample labels',f'{(fc.label=="Relatable").mean():.1%}' if len(fc) else 'N/A')])
    s=summarize(fp);top=s.sort_values('viral_score',ascending=False).iloc[0];insight(f'{top.topic} leads the selected sample with a mean weighted viral index of {top.viral_score:.1f} across {top.posts} posts. This is a simulated association, not a causal finding.')
    left,right=st.columns([1.45,1]);
    with left:
        with st.container(border=True):
            st.subheader('Growth trajectory');period=st.segmented_control('Aggregation',['Daily','Weekly','Monthly'],default='Weekly',key='growth_period');freq={'Daily':'D','Weekly':'W','Monthly':'MS'}.get(period,'W');g=fp.set_index('date').resample(freq).followers_gained.sum().cumsum().reset_index(); fig=px.area(g,x='date',y='followers_gained',labels={'followers_gained':'Cumulative gains','date':'Date'});fig.update_traces(line_color=PALETTE[1],fillcolor='rgba(54,217,206,.18)');chart(fig,'growth')
    with right:
        with st.container(border=True):
            st.subheader('Audience connection');counts=fc.label.value_counts().rename_axis('label').reset_index(name='count');chart(px.pie(counts,names='label',values='count',hole=.72,color='label',color_discrete_map={'Relatable':PALETTE[1],'Neutral':PALETTE[0]}),'donut');st.caption('Reference labels of sampled synthetic comments, not all platform comments.')
    with st.container(border=True):
        st.subheader('Topic leaderboard');st.caption('Ranked by average weighted viral index · highest first');rank_chart(s,'viral_score','topic','Mean viral index','leader')
    with st.container(border=True):
        st.subheader('High-value actions');q=s.melt(id_vars='topic',value_vars=['shares','saves'],var_name='action',value_name='count');chart(bar(q,x='topic',y='count',color='action',barmode='group'),'actions')
    st.subheader('Leading posts');table(fp.nlargest(10,'viral_score')[['post_id','date','topic','views','viral_score','engagement_rate','followers_gained']].round(2));download(fp,'filtered_content.csv','overview_export')

elif page=='Content Explorer':
    hero('02 / Content performance','Find the patterns.','Investigate format, timing, reach, retention and high-value engagement. Filters apply across this workspace.')
    metric=st.selectbox('Rank and compare by',['viral_score','engagement_rate','retention_rate','followers_gained','save_to_share'],format_func=lambda x:x.replace('_',' ').title());l,r=st.columns(2)
    with l:
        st.subheader('Format performance');chart(px.box(fp,x='duration_sec',y=metric,color='hook',points='outliers',color_discrete_sequence=PALETTE),'format')
    with r:
        st.subheader('Topic × posting time');pivot=fp.pivot_table(index='topic',columns='posting_slot',values=metric,aggfunc='mean');chart(go.Figure(go.Heatmap(z=pivot.to_numpy(),x=pivot.columns,y=pivot.index,colorscale='Tealgrn',hoverongaps=False,colorbar=dict(title='Mean'))),'heat')
    st.subheader('Engagement vs. growth');chart(px.scatter(fp,x='viral_score',y='followers_gained',color='topic',color_discrete_map=COLORS,size='views',hover_data=['post_id','duration_sec','engagement_rate','posting_slot'],opacity=.72),'scatter',420);st.caption('Correlation does not establish causation.')
    st.subheader('Search the post library');query=st.text_input('Post ID or topic',placeholder='P0042 or Academic pressure');q=fp[fp.post_id.str.contains(query,case=False,regex=False)|fp.topic.str.contains(query,case=False,regex=False)].sort_values(metric,ascending=False);table(q[['post_id','date','topic','duration_sec','hook','posting_slot','views','shares','saves','retention_rate','viral_score','engagement_rate','followers_gained']].round(3));download(q,'content_explorer.csv','content_export')

elif page=='Virality Lab':
    hero('03 / Predictive intelligence','Build a winning hypothesis.','Configure a hypothetical post and compare its predicted weighted viral index with the simulated historical baseline. Global content filters do not change the trained model.')
    l,r=st.columns([1,1.2])
    with l:
        with st.container(border=True):
            st.subheader('Content simulator');t=st.selectbox('Topic',CATEGORIES);d=st.radio('Duration',[15,30,60],horizontal=True,format_func=lambda n:f'{n}s');h=st.radio('Opening hook',['Visual','Text'],horizontal=True);cap=st.radio('Caption style',['Question','Statement'],horizontal=True);sl=st.radio('Posting time',['Morning','Evening'],horizontal=True);row=pd.DataFrame([[t,d,h,cap,sl]],columns=FEATURES);pred=float(vm.predict(row)[0]);base=p.viral_score.mean();st.caption('Predictions update as you change the inputs.')
    with r:
        with st.container(border=True):
            st.subheader('Predicted viral index');st.metric('Model estimate',f'{pred:.2f}',f'{pred-base:+.2f} vs historical mean');g=go.Figure(go.Indicator(mode='gauge+number',value=pred,gauge={'axis':{'range':[0,max(50,float(p.viral_score.max()),pred)]},'bar':{'color':PALETTE[1]},'steps':[{'range':[0,base],'color':'#26314d'}],'threshold':{'line':{'color':'#f8b568','width':3},'value':base}},number={'suffix':' pts'}));chart(g,'gauge',265);st.caption('Weighted index, not probability or guarantee. Orange marker = historical mean.')
    st.subheader('What-if comparison');scenarios=pd.DataFrame([[t,dd,hh,cap,ss] for dd in [15,30,60] for hh in ['Visual','Text'] for ss in ['Morning','Evening']],columns=FEATURES);scenarios['prediction']=vm.predict(scenarios);scenarios['variant']=scenarios.hook+' · '+scenarios.posting_slot;chart(bar(scenarios,x='duration_sec',y='prediction',color='variant',barmode='group',labels={'duration_sec':'Duration (s)','prediction':'Predicted index'}),'whatif');download(scenarios,'what_if_predictions.csv','viral_export');metric_row([('Holdout MAE',f'{m["viral_mae"]:.2f}'),('Baseline MAE',f'{m["viral_baseline_mae"]:.2f}'),('Holdout R²',f'{m["viral_r2"]:.3f}')]);st.caption('Random forest trained on 512 simulated posts; tested on 128 later posts.')

elif page=='Audience NLP':
    hero('04 / Language intelligence','Hear the audience.','Classify explicit relatability in text, explore topic-level signals and audit model errors. Not a psychological diagnosis.')
    l,r=st.columns([1,1]);
    with l:
        with st.container(border=True):
            st.subheader('Live comment classifier');txt=st.text_area('Enter a comment',value='I thought I was the only one facing this.',height=115);threshold=st.slider('Relatable probability threshold',0.0,1.0,.5,.05);classes=list(nlp.classes_);idx=classes.index('Relatable');
            if txt.strip():
                prob=float(nlp.predict_proba([txt])[0,idx]);st.metric('Predicted label','Relatable' if prob>=threshold else 'Neutral');st.progress(prob,text=f'Model score: {prob:.1%} relatable');st.caption('Model score is not calibrated on real comments. Changing the threshold changes this prediction only.')
    with r:
        with st.container(border=True):
            st.subheader('Relatability by topic');q=fc.assign(rel=fc.label.eq('Relatable')).groupby('topic',as_index=False).rel.mean();q['rel']=q.rel*100;rank_chart(q,'rel','topic','Reference labels (%)','nlp_topic',suffix='%')
    t1,t2,t3=st.tabs(['Batch analyzer','Comment explorer','Model audit'])
    with t1:
        st.caption('Paste one comment per line, or upload a CSV containing a comment_text column.');batch=st.text_area('Batch input','This is literally my experience.\nNice editing.\nI have been through this too.',height=120);upload=st.file_uploader('Upload comment CSV',type=['csv'],key='nlp_upload');texts=[x.strip() for x in batch.splitlines() if x.strip()];
        if upload is not None:
            try:
                raw=pd.read_csv(upload);texts=raw['comment_text'].dropna().astype(str).str.strip().tolist();texts=[x for x in texts if x]
            except Exception as e: st.error(f'Could not read CSV: {e}');texts=[]
        if texts:
            if len(texts)>5000: st.warning('Showing the first 5,000 comments only.')
            texts=texts[:5000];scores=nlp.predict_proba(texts)[:,idx];res=pd.DataFrame({'comment_text':texts,'relatable_score':scores,'prediction':np.where(scores>=threshold,'Relatable','Neutral')});table(res.round(3));download(res,'nlp_batch_predictions.csv','batch_export')
    with t2:
        lab=st.selectbox('Predicted label',['All','Relatable','Neutral']);search=st.text_input('Search comments');q=fc[fc.comment_text.str.contains(search,case=False,regex=False)];q=q if lab=='All' else q[q.predicted_label==lab];table(q[['topic','comment_text','label','predicted_label']]);download(q,'comment_explorer.csv','comment_export')
    with t3:
        st.caption('Global evaluation uses held-out template families, not current sidebar filters.');metric_row([('Accuracy',f'{m["nlp"]["accuracy"]:.1%}'),('Macro F1',f'{m["nlp"]["macro avg"]["f1-score"]:.3f}'),('Holdout comments',f'{len(hold):,}')]);cm=pd.crosstab(hold.label,hold.prediction).reindex(index=['Neutral','Relatable'],columns=['Neutral','Relatable'],fill_value=0);fig=go.Figure(go.Heatmap(z=cm.to_numpy(),x=cm.columns,y=cm.index,colorscale='Purples',text=cm.to_numpy(),texttemplate='%{text}'));fig.update_layout(xaxis_title='Predicted',yaxis_title='Reference');chart(fig,'confusion');table(hold.loc[hold.label!=hold.prediction,['comment_text','label','prediction']]);st.caption('Template-based synthetic evaluation does not establish real-world accuracy.')

elif page=='A/B Experiment':
    hero('05 / Experimentation','Test, don’t guess.','Compare simulated short and long formats with Welch’s independent-samples t-test. Use the confidence control to explore statistical uncertainty.')
    alpha=st.select_slider('Significance level (α)',options=[.01,.05,.10],value=.05);up=st.file_uploader('Optional: upload independent experimental observations (variant, engagement_rate)',type=['csv'],key='ab_upload');exp=a.copy();source='Synthetic experiment'
    if up is not None:
        try:
            raw=pd.read_csv(up);exp=raw[['variant','engagement_rate']].copy();exp.engagement_rate=pd.to_numeric(exp.engagement_rate,errors='raise');
            if not set(exp.variant.unique())=={'Short','Long'} or not np.isfinite(exp.engagement_rate).all() or (exp.engagement_rate<0).any(): raise ValueError('Use Short and Long variants and finite non-negative rates.')
            source='User-uploaded data (provenance unverified)'
        except Exception as e: st.error(str(e));st.stop()
    st.caption(source+' · Separate experiment; global content filters are not applied.');
    try: e=experiment(exp,alpha)
    except ValueError as err: st.error(str(err));st.stop()
    metric_row([('Short mean',f'{e["mean_a"]:.2f}%'),('Long mean',f'{e["mean_b"]:.2f}%'),('Difference',f'{e["delta"]:+.2f} pp'),('p-value',f'{e["p"]:.3g}')]);insight(f'{"Reject" if e["p"]<alpha else "Do not reject"} equal means at α = {alpha:.2f}. {100*(1-alpha):.0f}% CI for short minus long: [{e["lower"]:.2f}, {e["upper"]:.2f}] percentage points. Interpretation depends on valid independent observations and experimental design.')
    l,r=st.columns(2)
    with l:
        st.subheader('Distribution');chart(px.violin(exp,x='variant',y='engagement_rate',color='variant',box=True,points='all',color_discrete_sequence=PALETTE),'ab_violin')
    with r:
        st.subheader('Mean difference with uncertainty');fig=go.Figure(go.Scatter(x=[e['delta']],y=['Short − Long'],mode='markers',marker=dict(size=17,color=PALETTE[1]),error_x=dict(type='data',symmetric=False,array=[e['upper']-e['delta']],arrayminus=[e['delta']-e['lower']])));fig.add_vline(x=0,line_dash='dash',line_color='#f8b568');fig.update_layout(xaxis_title='Percentage points');chart(fig,'ab_ci')
    table(pd.DataFrame([{'variant':'Short','n':e['n_a'],'mean':e['mean_a']},{'variant':'Long','n':e['n_b'],'mean':e['mean_b']}]).round(3));download(pd.DataFrame([e|{'alpha':alpha,'source':source}]),'ab_analysis.csv','ab_export');st.caption('The simulated difference was built into the data generator. No real causal claim is supported.')

elif page=='Trend Radar':
    hero('06 / Forecasting','See what might rise next.','Explore historical simulated interest and generate adjustable future forecasts. Dates are relative to the end of the 2025 simulation, not today.')
    l,r,s,t=st.columns(4);topic=l.selectbox('Topic',CATEGORIES);window=r.selectbox('History (days)',[90,180,365],index=1);horizon=s.slider('Forecast days',7,30,14);method=t.selectbox('Model',['Seasonal regression','Moving average']);obs,fut=forecast(tr,topic,horizon,window,method);metric_row([('Last observed score',f'{obs.interest.iloc[-1]:.1f}'),('Forecast final score',f'{fut.interest.iloc[-1]:.1f}'),('Forecast change',f'{fut.interest.iloc[-1]-obs.interest.iloc[-1]:+.1f}'),('Original holdout MAE',f'{m["forecast_mae"]:.2f}')]);fig=go.Figure();fig.add_trace(go.Scatter(x=obs.date,y=obs.interest,name='Observed (simulated)',line=dict(color=PALETTE[0])));fig.add_trace(go.Scatter(x=pd.concat([obs.date.tail(1),fut.date]),y=pd.concat([obs.interest.tail(1),fut.interest]),name='Forecast',line=dict(color=PALETTE[1],dash='dash')));fig.add_vrect(x0=fut.date.min(),x1=fut.date.max(),fillcolor=PALETTE[1],opacity=.08,line_width=0);fig.update_yaxes(range=[0,100],title='Interest index');chart(fig,'forecast',420)
    st.subheader('Emerging topic ranking');rank=[]
    for tt in CATEGORIES:
        oo,ff=forecast(tr,tt,horizon,window,method);rank.append({'topic':tt,'forecast_mean':ff.interest.mean(),'change':ff.interest.iloc[-1]-oo.interest.iloc[-1]})
    rank=pd.DataFrame(rank).sort_values('change',ascending=False);rank_chart(rank,'change','topic','Predicted end change','trend_rank');table(rank.round(2));download(fut.assign(topic=topic),'trend_forecast.csv','trend_export');st.caption('Original MAE belongs to the fixed 365-day seasonal model in the pipeline, not the adjusted model. No real external trends used.')

elif page=='Strategy Studio':
    hero('07 / Prescriptive analytics','Turn insight into action.','Generate a ranked strategy from the selected posts, then assemble a downloadable creative plan.')
    l,r=st.columns(2);objective=l.selectbox('Optimization objective',['Predicted viral score','Historical engagement','Historical followers gained']);minimum=r.slider('Minimum historical examples per combination',1,10,3);rec=recommend(fp,vm,minimum,objective)
    if rec.empty: st.info('Not enough posts per combination. Lower the minimum or broaden sidebar filters.')
    else:
        best=rec.iloc[0];metric_row([('Top topic',best.topic),('Duration',f'{best.duration_sec}s'),('Hook',best.hook),('Posting slot',best.posting_slot)]);insight(f'Leading configuration: {best.caption_style.lower()} caption, {best.observations} selected historical examples, predicted index {best.predicted_viral_score:.2f}. Treat it as a testable hypothesis, not a guaranteed outcome.');ranked=rec.head(12).copy();ranked['configuration']=ranked.topic+' · '+ranked.duration_sec.astype(str)+'s · '+ranked.hook+' · '+ranked.posting_slot+' · '+ranked.caption_style;rank_key={'Predicted viral score':'predicted_viral_score','Historical engagement':'historical_engagement','Historical followers gained':'historical_followers'}[objective];rank_chart(ranked,rank_key,'configuration',objective,'strategy_rank',height=640);table(rec.head(20).round(2));download(rec,'strategy_rankings.csv','strategy_export')
    st.subheader('Creative content planner');st.caption('Original scripts are unpublished drafts. Select topics, dates and add notes; export your plan.');chosen=st.multiselect('Include topics',CATEGORIES,default=CATEGORIES[:3]);start=st.date_input('Plan start date',value=pd.Timestamp.today().date());draft=plan[plan.topic.isin(chosen)].copy();draft['planned_date']=pd.date_range(start,periods=len(draft),freq='2D').date;draft['notes']='';edit=st.data_editor(draft[['planned_date','topic','hook','script','caption','duration_sec','status','notes']],hide_index=True,use_container_width=True,key='plan_editor',disabled=['status']);download(edit,'creative_schedule.csv','plan_export');
    with st.expander('Read the original content series'):
        for row in draft.itertuples(): st.markdown(f'**{row.topic} — {row.hook}**');st.write(row.script);st.caption(row.caption)

elif page=='Data & Validation':
    hero('08 / Trust center','Know your evidence.','Inspect data quality, model evaluation, the database and submission readiness. Full dataset scope.')
    metric_row([('Posts',f'{len(p):,}'),('Sampled comments',f'{len(c):,}'),('Experiment rows',f'{len(a):,}'),('Trend rows',f'{len(tr):,}')]);st.warning('All bundled data is simulated. No real platform credentials, real comments, current keyword feeds or published experimental posts have been supplied.');tabs=st.tabs(['Data library','SQL explorer','Model metrics','Deliverables'])
    with tabs[0]:
        data={'Content metrics':p,'Audience comments':c,'A/B observations':a,'Keyword trends':tr};sel=st.selectbox('Dataset',list(data));df=data[sel];table(pd.DataFrame({'column':df.columns,'dtype':df.dtypes.astype(str).values,'missing':df.isna().sum().values}));st.caption(f'{df.duplicated().sum()} exact duplicate rows');table(df.head(200));download(df,'data_export.csv','data_export')
    with tabs[1]:
        queries={'Topic leaderboard':'SELECT topic, COUNT(*) AS posts, ROUND(AVG(viral_score),2) AS mean_viral FROM content_metrics GROUP BY topic ORDER BY mean_viral DESC','Save/share by topic':'SELECT topic, ROUND(SUM(saves)*1.0/NULLIF(SUM(shares),0),2) AS save_share FROM content_metrics GROUP BY topic ORDER BY save_share DESC','Comment reference labels':'SELECT p.topic, c.label, COUNT(*) AS comments FROM audience_comments c JOIN content_metrics p ON c.post_id=p.post_id GROUP BY p.topic,c.label','Weekly post counts':"SELECT strftime('%Y-%W',date) AS week, COUNT(*) AS posts FROM content_metrics GROUP BY week ORDER BY week"};q=st.selectbox('Read-only query',list(queries));st.code(queries[q],language='sql');
        with sqlite3.connect(f'file:{R / "database/socialpulse.db"}?mode=ro',uri=True) as db: result=pd.read_sql_query(queries[q],db)
        table(result);download(result,'sql_result.csv','sql_export')
    with tabs[2]:
        metric_row([('Virality MAE',f'{m["viral_mae"]:.2f}'),('NLP accuracy',f'{m["nlp"]["accuracy"]:.1%}'),('Forecast MAE',f'{m["forecast_mae"]:.2f}')]);table(pd.DataFrame([{'model':'Virality','validation':'Chronological holdout: 128 posts','limitation':'Synthetic only'},{'model':'NLP','validation':'Held-out template groups: 1,301 comments','limitation':'Not real audience labels'},{'model':'Forecast','validation':'Last 28 days per topic','limitation':'Synthetic seasonal structure'}]));st.json({k:v for k,v in m.items() if k!='recommendations'},expanded=False)
    with tabs[3]:
        table(pd.DataFrame([('Interactive analytics dashboard','Implemented source'),('Structured dataset','Simulated CSVs'),('NLP model','Trained on simulated labels'),('Strategy report','Included'),('Creative content series','Eight unpublished drafts'),('Real extraction and testing','Outstanding')],columns=['UNLOX requirement','Status']));st.download_button('↓ Strategy report PDF',(R/'reports/strategy_report.pdf').read_bytes(),'SocialPulse_Strategy_Report.pdf','application/pdf');st.download_button('↓ Original creative plan',(R/'content_series/content_plan.csv').read_bytes(),'content_plan.csv','text/csv')
st.divider();st.caption('SOCIALPULSE STUDIO  /  UNLOX major project  /  Simulated demonstration — not real-world evidence')
