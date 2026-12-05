"""Pure analytics functions for the SocialPulse Studio dashboard."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

FEATURES=['topic','duration_sec','hook','caption_style','posting_slot']

def filter_posts(p, topics, duration, hook, slot, dates):
    mask=p.topic.isin(topics)&p.duration_sec.isin(duration)&p.hook.isin(hook)&p.posting_slot.isin(slot)
    if len(dates)==2:
        mask &= p.date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))
    return p.loc[mask].copy()

def aggregate(p):
    views=p.views.sum(); shares=p.shares.sum()
    interactions=p[['likes','shares','saves','comments_count']].sum().sum()
    return dict(views=int(views), posts=len(p), followers=int(p.followers_gained.sum()), interactions=int(interactions), engagement=100*interactions/views if views else np.nan, ratio=p.saves.sum()/shares if shares else np.nan, viral=p.viral_score.mean())

def summarize(p):
    g=p.groupby('topic',as_index=False).agg(posts=('post_id','size'),views=('views','sum'),shares=('shares','sum'),saves=('saves','sum'),followers=('followers_gained','sum'),viral_score=('viral_score','mean'),engagement=('engagement_rate','mean'))
    g['save_to_share']=g.saves/g.shares.replace(0,np.nan)
    return g

def experiment(a,alpha=.05):
    x=a.loc[a.variant=='Short','engagement_rate'].dropna().to_numpy(); y=a.loc[a.variant=='Long','engagement_rate'].dropna().to_numpy()
    if min(len(x),len(y))<2: raise ValueError('At least two observations per variant are required.')
    v1=x.var(ddof=1)/len(x);v2=y.var(ddof=1)/len(y); se=np.sqrt(v1+v2)
    if se==0: raise ValueError('The experiment needs nonzero variance.')
    df=(v1+v2)**2/(v1**2/(len(x)-1)+v2**2/(len(y)-1))
    delta=x.mean()-y.mean(); t,p=stats.ttest_ind(x,y,equal_var=False); margin=stats.t.ppf(1-alpha/2,df)*se
    return dict(n_a=len(x),n_b=len(y),mean_a=x.mean(),mean_b=y.mean(),delta=delta,p=p,t=t,lower=delta-margin,upper=delta+margin,lift=100*delta/y.mean() if y.mean() else np.nan)

def forecast(data,topic,horizon=7,window=90,method='Seasonal regression'):
    q=data.loc[data.topic==topic].sort_values('date').tail(window).copy()
    n=len(q); y=q.interest.to_numpy(); t=np.arange(n); future=np.arange(n,n+horizon)
    if method=='Moving average':
        pred=np.repeat(y[-7:].mean(),horizon)
    else:
        def design(z):
            z=np.asarray(z);return np.column_stack([z,np.sin(z*2*np.pi/90),np.cos(z*2*np.pi/90)])
        lm=LinearRegression().fit(design(t),y); pred=lm.predict(design(future))
    f=pd.DataFrame({'date':pd.date_range(q.date.iloc[-1]+pd.Timedelta(days=1),periods=horizon),'interest':np.clip(pred,0,100),'series':'Forecast'})
    q['series']='Observed (simulated)'
    return q[['date','interest','series']],f

def recommend(p, model, min_count=3, objective='Predicted viral score'):
    out=p.groupby(FEATURES,as_index=False).agg(observations=('post_id','size'),historical_viral_score=('viral_score','mean'),historical_engagement=('engagement_rate','mean'),historical_followers=('followers_gained','mean'))
    out=out[out.observations>=min_count].copy()
    if out.empty: return out.assign(predicted_viral_score=pd.Series(dtype=float))
    out['predicted_viral_score']=model.predict(out[FEATURES])
    key={'Predicted viral score':'predicted_viral_score','Historical engagement':'historical_engagement','Historical followers gained':'historical_followers'}[objective]
    return out.sort_values(key,ascending=False)
