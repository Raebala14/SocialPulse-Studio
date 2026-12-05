"""Reproducible synthetic demonstration; no observations from real users."""
from pathlib import Path
import json, sqlite3
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score, classification_report
import joblib
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'; O=ROOT/'outputs'
for p in (D,O): p.mkdir(exist_ok=True)
rng=np.random.default_rng(42)
topics=['Academic pressure','Social anxiety','Loneliness','Relationships','Procrastination','Career uncertainty','Friendship','College life']
strength=dict(zip(topics,[1.35,1.2,1.15,.85,1.1,.95,.8,1.0]))
N=640
rows=[]
for i in range(N):
 t=rng.choice(topics); dur=int(rng.choice([15,30,60])); hook=rng.choice(['Visual','Text']); caption=rng.choice(['Question','Statement']); slot=rng.choice(['Morning','Evening']); date=pd.Timestamp('2025-01-01')+pd.Timedelta(days=i//2)
 factor=strength[t]*(1.14 if dur<=30 else .88)*(1.1 if hook=='Visual' else 1)*(1.13 if slot=='Evening' else 1)*rng.lognormal(0,.20)
 views=int(rng.integers(1500,22000)); likes=int(views*.055*factor); shares=int(views*.013*factor*rng.uniform(.8,1.2)); saves=int(views*.018*factor*rng.uniform(.8,1.2)); comments=int(views*.008*factor)
 rows.append([f'P{i+1:04}',date.date().isoformat(),t,dur,hook,caption,slot,views,likes,shares,saves,comments,round(min(.98,.40*factor),3),int(views*.003*factor),'simulated'])
p=pd.DataFrame(rows,columns=['post_id','date','topic','duration_sec','hook','caption_style','posting_slot','views','likes','shares','saves','comments_count','retention_rate','followers_gained','source'])
p['engagement_rate']=100*(p.likes+p.shares+p.saves+p.comments_count)/p.views
p['viral_score']=100*(p.likes+4*p.shares+3*p.saves+2*p.comments_count)/p.views
p['save_to_share']=p.saves/p.shares.replace(0,np.nan)
p.to_csv(D/'content_metrics.csv',index=False)
# Synthetic text templates; entire template families held out for testing.
rel=['I feel exactly the same about {t}','This reminds me of my own experience with {t}','I thought I was alone in facing {t}','I struggle with {t} too','My life feels like this when dealing with {t}','This describes what I experience with {t}','I have been through this myself: {t}','Finally someone understands my experience of {t}','I can relate to this feeling about {t}','This is what happens to me with {t}','I deal with {t} every week','I recognise myself in this story of {t}']
neu=['Nice video about {t}','What software did you use for {t}','Thanks for posting about {t}','Interesting explanation of {t}','The editing on {t} looks good','What is the next topic after {t}','The background music is nice in this {t} video','Can you share the source for {t}','Good camera angle in the {t} clip','How long did it take to make this {t} video','Please add subtitles to this {t} post','The title mentions {t}']
cs=[]
for i in range(5120):
 row=p.iloc[int(rng.integers(N))]; label='Relatable' if rng.random()<min(.8,.48*strength[row.topic]) else 'Neutral'; j=int(rng.integers(12)); template=(rel if label=='Relatable' else neu)[j]; cs.append([f'C{i+1:05}',row.post_id,template.format(t=row.topic.lower()),label,f'{label}-{j}','simulated'])
c=pd.DataFrame(cs,columns=['comment_id','post_id','comment_text','label','template_group','source'])
c.to_csv(D/'audience_comments.csv',index=False)
# Chronological holdout for post model; no engagement inputs.
features=['topic','duration_sec','hook','caption_style','posting_slot']
pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),[x for x in features if x!='duration_sec']),('num',StandardScaler(),['duration_sec'])])
model=make_pipeline(pre,RandomForestRegressor(n_estimators=100,min_samples_leaf=5,random_state=42,n_jobs=2))
cut=512; model.fit(p.iloc[:cut][features],p.iloc[:cut].viral_score); pred=model.predict(p.iloc[cut:][features]); joblib.dump(model,O/'virality_model.joblib')
# Hold out 3 template families per class, not random duplicated text rows.
train=~c.template_group.str.extract(r'-(\d+)$')[0].astype(int).isin([2,7,10]); nlp=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(max_iter=1000,random_state=42)); nlp.fit(c.loc[train,'comment_text'],c.loc[train,'label']); test=c.loc[~train].copy(); test['prediction']=nlp.predict(test.comment_text); test.to_csv(O/'nlp_holdout_predictions.csv',index=False); joblib.dump(nlp,O/'nlp_model.joblib')
c['predicted_label']=nlp.predict(c.comment_text); c[['comment_id','post_id','predicted_label']].to_csv(O/'comment_predictions.csv',index=False)
# Separate randomized simulated experiment: one independent observation per group member.
a=[]
for i in range(240):
 group='Short' if i<120 else 'Long'; value=max(0,rng.normal(10.5 if group=='Short' else 8.8,2.4)); a.append([f'E{i+1:03}',group,round(value,3),'simulated'])
a=pd.DataFrame(a,columns=['observation_id','variant','engagement_rate','source']); a.to_csv(D/'ab_test_results.csv',index=False)
x=a[a.variant=='Short'].engagement_rate;y=a[a.variant=='Long'].engagement_rate; tt=ttest_ind(x,y,equal_var=False)
# 365 days per topic, last 28 held out; forecast seven future days after refitting.
tr=[]; fc=[]; ferr=[]
for j,t in enumerate(topics):
 vals=np.clip(25+j*2+np.arange(365)*(.07+j*.008)+8*np.sin(np.arange(365)*2*np.pi/90+j)+rng.normal(0,3,365),0,100)
 for i,v in enumerate(vals): tr.append([str((pd.Timestamp('2025-01-01')+pd.Timedelta(days=i)).date()),t,round(v,2),'simulated'])
 def design(z):
  z=np.array(z);return np.column_stack([z,np.sin(z*2*np.pi/90),np.cos(z*2*np.pi/90)])
 lm=LinearRegression().fit(design(range(337)),vals[:337]); ferr.append(mean_absolute_error(vals[337:],lm.predict(design(range(337,365)))))
 lm.fit(design(range(365)),vals)
 for i,v in zip(range(365,372),lm.predict(design(range(365,372)))):fc.append([str((pd.Timestamp('2025-01-01')+pd.Timedelta(days=i)).date()),t,round(float(np.clip(v,0,100)),2)])
tr=pd.DataFrame(tr,columns=['date','topic','interest','source']);tr.to_csv(D/'keyword_trends.csv',index=False)
f=pd.DataFrame(fc,columns=['date','topic','forecast_interest']);f.to_csv(O/'trend_forecast.csv',index=False)
# Rank combinations by model predictions, requiring >= 5 historical examples.
rec=p.groupby(features,as_index=False).agg(observations=('post_id','size'),historical_viral_score=('viral_score','mean'));rec=rec[rec.observations>=5].copy();rec['predicted_viral_score']=model.predict(rec[features]);rec=rec.sort_values('predicted_viral_score',ascending=False);rec.to_csv(O/'recommendations.csv',index=False)
summary=p.groupby('topic',as_index=False).agg(posts=('post_id','size'),views=('views','sum'),shares=('shares','sum'),saves=('saves','sum'),followers=('followers_gained','sum'),viral_score=('viral_score','mean'))
summary['save_to_share']=summary.saves/summary.shares;summary.to_csv(O/'topic_summary.csv',index=False)
metrics={'source':'simulated','posts':len(p),'comments':len(c),'views':int(p.views.sum()),'followers':int(p.followers_gained.sum()),'relatable_pct':round(100*(c.label=='Relatable').mean(),2),'viral_mae':float(mean_absolute_error(p.iloc[cut:].viral_score,pred)),'viral_baseline_mae':float(mean_absolute_error(p.iloc[cut:].viral_score,np.repeat(p.iloc[:cut].viral_score.mean(),len(pred)))),'viral_r2':float(r2_score(p.iloc[cut:].viral_score,pred)),'nlp':classification_report(test.label,test.prediction,output_dict=True,zero_division=0),'ab_short':float(x.mean()),'ab_long':float(y.mean()),'ab_p':float(tt.pvalue),'ab_t':float(tt.statistic),'forecast_mae':float(np.mean(ferr)),'top_topic':str(summary.sort_values('viral_score',ascending=False).iloc[0].topic),'recommendations':rec.head(10).to_dict('records')}
(O/'metrics.json').write_text(json.dumps(metrics,indent=2))
with sqlite3.connect(ROOT/'database/socialpulse.db') as db:
 for name,df in [('content_metrics',p),('audience_comments',c),('ab_test_results',a),('keyword_trends',tr),('trend_forecast',f),('recommendations',rec)]: df.to_sql(name,db,if_exists='replace',index=False)
 db.execute('CREATE UNIQUE INDEX IF NOT EXISTS posts_id ON content_metrics(post_id)');db.execute('CREATE INDEX IF NOT EXISTS comment_post ON audience_comments(post_id)')
print(json.dumps({k:v for k,v in metrics.items() if k not in ['recommendations','nlp']},indent=2));print('NLP held-out accuracy',metrics['nlp']['accuracy'])
