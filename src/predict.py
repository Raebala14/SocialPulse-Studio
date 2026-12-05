from pathlib import Path
import argparse,joblib,pandas as pd
r=Path(__file__).resolve().parents[1]/'outputs'
p=argparse.ArgumentParser();p.add_argument('--comment');p.add_argument('--topic',default='Academic pressure');p.add_argument('--duration',type=int,choices=[15,30,60],default=15);p.add_argument('--hook',choices=['Visual','Text'],default='Visual');p.add_argument('--caption',choices=['Question','Statement'],default='Question');p.add_argument('--slot',choices=['Morning','Evening'],default='Evening');a=p.parse_args()
if a.comment:print('Synthetic-trained NLP prediction:',joblib.load(r/'nlp_model.joblib').predict([a.comment])[0])
else:print('Synthetic-trained predicted viral index:',joblib.load(r/'virality_model.joblib').predict(pd.DataFrame([dict(topic=a.topic,duration_sec=a.duration,hook=a.hook,caption_style=a.caption,posting_slot=a.slot)]))[0])
