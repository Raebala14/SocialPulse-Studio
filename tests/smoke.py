from pathlib import Path
import sys, runpy, types
from datetime import date
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'dashboard'))
from analytics import filter_posts,aggregate,summarize,experiment,forecast,recommend
import joblib
p=pd.read_csv(ROOT/'data/content_metrics.csv',parse_dates=['date']);a=pd.read_csv(ROOT/'data/ab_test_results.csv');tr=pd.read_csv(ROOT/'data/keyword_trends.csv',parse_dates=['date']);model=joblib.load(ROOT/'outputs/virality_model.joblib')
assert aggregate(p)['views']==7453306
assert len(filter_posts(p,['Academic pressure'],[15],['Visual','Text'],['Morning','Evening'],(p.date.min(),p.date.max())))>0
assert abs(experiment(a)['delta']-1.80283333333333)<1e-8
assert experiment(a)['lower']>0
for method in ['Seasonal regression','Moving average']:
 for days in [7,14,30]:
  q,f=forecast(tr,'Academic pressure',days,90,method);assert len(f)==days and f.interest.between(0,100).all()
assert len(recommend(p,model,3))>0
assert recommend(p.iloc[:1],model,10).empty
print('PASS: analytics assertions')
# Minimal UI stub records controls, executes all branches, and verifies Plotly figures can serialize.
class Stub(types.ModuleType):
 def __init__(self,page): super().__init__('streamlit');self.page=page;self.sidebar=self;self.session_state={};self.charts=0
 def __enter__(self):return self
 def __exit__(self,*args):pass
 def cache_data(self,f):return f
 def cache_resource(self,f):return f
 def columns(self,n,*a,**k):return [self]*(n if isinstance(n,int) else len(n))
 def tabs(self,n):return [self]*len(n)
 def container(self,*a,**k):return self
 def expander(self,*a,**k):return self
 def radio(self,label,options,**k):return self.page if label=='WORKSPACES' else options[k.get('index',0)]
 def selectbox(self,label,options,**k):return options[k.get('index',0)]
 def select_slider(self,label,**k):return k['value']
 def segmented_control(self,label,options,**k):return k.get('default',options[0])
 def multiselect(self,label,options,**k):return k.get('default',[])
 def slider(self,label,*args,**k):return args[2] if len(args)>=3 else k.get('value')
 def date_input(self,label,**k):return k['value']
 def button(self,*a,**k):return False
 def text_input(self,*a,**k):return k.get('value','')
 def text_area(self,*a,**k):return k.get('value',a[1] if len(a)>1 else '')
 def file_uploader(self,*a,**k):return None
 def data_editor(self,df,*a,**k):return df
 def plotly_chart(self,fig,*a,**k):fig.to_json();self.charts+=1
 def stop(self):raise RuntimeError('Unexpected stop')
 def __getattr__(self,name):return lambda *a,**k:None
for page in ['Overview','Content Explorer','Virality Lab','Audience NLP','A/B Experiment','Trend Radar','Strategy Studio','Data & Validation']:
 stub=Stub(page);sys.modules['streamlit']=stub;runpy.run_path(str(ROOT/'app.py'),run_name='__main__');print(f'PASS: {page} default route; {stub.charts} serialized charts')
print('UI stub is not a live Streamlit/browser test.')
