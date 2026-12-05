"""Validate authorized platform CSV exports normalized to the documented schema.
Do not overwrite the demonstration dataset. Run: python src/import_export.py path.csv
"""
from pathlib import Path
import sys
import pandas as pd
root=Path(__file__).resolve().parents[1]
required=['post_id','date','topic','duration_sec','hook','caption_style','posting_slot','views','likes','shares','saves','comments_count','retention_rate','followers_gained']
if __name__=='__main__':
 if len(sys.argv)!=2: raise SystemExit('Usage: python src/import_export.py normalized_export.csv')
 df=pd.read_csv(sys.argv[1]); missing=set(required)-set(df.columns)
 if missing: raise ValueError(f'Missing fields: {sorted(missing)}. Do not substitute zero for unavailable metrics.')
 df=df[required].drop_duplicates('post_id').copy(); df['date']=pd.to_datetime(df.date,errors='raise').dt.date.astype(str)
 nums=required[7:]; df[nums]=df[nums].apply(pd.to_numeric,errors='raise');df['duration_sec']=pd.to_numeric(df.duration_sec,errors='raise')
 if df.isna().any().any() or (df[nums]<0).any().any() or (df.views<=0).any() or (df.duration_sec<=0).any() or (df.retention_rate>1).any():raise ValueError('Invalid or missing metrics; review export')
 df['source']='authorized_export';df['engagement_rate']=100*(df.likes+df.shares+df.saves+df.comments_count)/df.views;df['viral_score']=100*(df.likes+4*df.shares+3*df.saves+2*df.comments_count)/df.views;df['save_to_share']=df.saves/df.shares.replace(0,float('nan'))
 df.to_csv(root/'data/authorized_content_metrics.csv',index=False);print('Validated',len(df),'posts; saved separately. Retrain and revalidate before interpreting results.')
