import pathlib,json,collections,math,csv,html,statistics
BASE=pathlib.Path.cwd(); OUT=BASE/'outputs/sarcasm-analysis'; RAW=BASE/'work/core-results-complete'
gold=json.load(open(BASE/'outputs/sarcasm-cluster/data/gold.json'));gold={r['id']:r for r in gold if r['split']=='primary'}
summary=json.load(open(RAW/'summary-v2-core.json'));models=['resonance1','resonance2','qwen','voxtral'];names=['Resonance 1','Resonance 2','Qwen2-Audio','Voxtral Mini'];colors=['#247f83','#66a5a2','#d97553','#7c76b4'];BG='#fcfaf6';INK='#172d3c';MUTED='#637681';GRID='#e1e5e4'
textmap=json.load(open(BASE/'outputs/sarcasm-cluster/data/analysis-text.json'))
records={}; pairs=collections.defaultdict(dict);orders={};preds={}
for m in models:
 records[m]={};orders[m]={};preds[m]={}
 for rid,g in gold.items():
  if m.startswith('resonance'):
   r=json.load(open(RAW/m/(rid+'.json')));s=r['sarcasm_score'];pr=[r['prediction']]
  else:
   rr=[json.load(open(RAW/'v2'/m/f'{rid}-{i}.json')) for i in [0,1]];s=sum(r['sarcasm_score'] for r in rr)/2;pr=[r['prediction'] for r in rr];orders[m][rid]=[r['sarcasm_score'] for r in rr]
  records[m][rid]=s;preds[m][rid]=pr;pairs[g['pair']][g['label']]=rid
pairs=sorted(pairs.items(),key=lambda p:(gold[p[1]['genuine']]['sentence'],p[0]));pairrows=[]
for i,(pair,ids) in enumerate(pairs):
 row={'review_id':f'P{i+1:03}','sentence_id':gold[ids['genuine']]['sentence'],'sentence':textmap[ids['genuine']],'genuine_recording':ids['genuine'],'sarcastic_recording':ids['sarcastic']}
 for m in models:
  d=records[m][ids['sarcastic']]-records[m][ids['genuine']];row[m+'_margin']=d;row[m+'_rank_correct']=int(d>0)
 row['qwen_order_changed_clips']=sum(preds['qwen'][rid][0]!=preds['qwen'][rid][1] for rid in ids.values())
 row['voxtral_order_changed_clips']=sum(preds['voxtral'][rid][0]!=preds['voxtral'][rid][1] for rid in ids.values())
 row['models_rank_correct']=sum(row[m+'_rank_correct'] for m in models);pairrows.append(row)
with (OUT/'pair-errors.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(pairrows[0]));writer.writeheader();writer.writerows(pairrows)
failcount=collections.Counter(4-r['models_rank_correct'] for r in pairrows);joint={}
for a in models:
 joint[a]={b:sum(not r[a+'_rank_correct'] and not r[b+'_rank_correct'] for r in pairrows) for b in models}
sentences=collections.defaultdict(list)
for r in pairrows:sentences[r['sentence_id']].append(r)
sentence_rows=sorted([{'sentence_id':k,'sentence':v[0]['sentence'],'pairs':len(v),'failed_model_pair_tests':sum(4-r['models_rank_correct'] for r in v),'total_model_pair_tests':4*len(v)} for k,v in sentences.items()],key=lambda r:(-r['failed_model_pair_tests']/r['total_model_pair_tests'],-r['pairs']))
confusions={}
for m in models:
 for order in ([0] if m.startswith('resonance') else [0,1]):
  counts=collections.Counter((g['label'],preds[m][rid][order]) for rid,g in gold.items());confusions[f'{m}/{order}']={f'{a}_as_{b}':counts[a,b] for a in ['genuine','sarcastic'] for b in ['genuine','sarcastic']}
analysis={'pair_failure_counts':dict(failcount),'joint_pair_failures':joint,'classification_confusions':confusions,'sentences':sentence_rows,'all_models_fail':[r for r in pairrows if r['models_rank_correct']==0],'all_models_succeed':sum(r['models_rank_correct']==4 for r in pairrows)}
(OUT/'error-analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
class SVG:
 def __init__(self,title,subtitle,w=1200,h=650):
  self.w=w;self.h=h;self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="100%" height="100%" fill="{BG}"/>'];self.text(44,45,title,27,INK,'600');self.text(44,73,subtitle,14,MUTED)
 def text(self,x,y,s,size=14,color=INK,weight='400',anchor='start'):
  self.parts.append(f'<text x="{x}" y="{y}" font-family="Helvetica,Arial,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(s))}</text>')
 def line(self,x1,y1,x2,y2,color=GRID,width=1,dash=''):
  self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
 def circle(self,x,y,r,color,stroke='none',opacity=1):self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{stroke}" opacity="{opacity}"/>')
 def rect(self,x,y,w,h,color):self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')
 def path(self,pts,color,width=2):self.parts.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in pts)+f'" fill="none" stroke="{color}" stroke-width="{width}"/>')
 def save(self,name):
  self.text(44,self.h-18,'Ambiguity-Bench | 84 unanimous pairs · 168 recordings | Saved model outputs only',11,MUTED);(OUT/'figures'/f'{name}.svg').write_text(''.join(self.parts)+'</svg>')
def key(m,group='primary_all'):
 return f'{m}/{group}/'+('order-None' if m.startswith('resonance') else 'main_order_averaged_score')
def axes(s,x,y,w,h,xlabel,ylabel,limit=1):
 for t in [0,.25,.5,.75,1]:
  s.line(x,y+h-t*h,x+w,y+h-t*h);s.text(x-10,y+h-t*h+4,f'{t*limit:.2f}',11,MUTED,anchor='end');s.text(x+t*w,y+h+20,f'{t*limit:.2f}',11,MUTED,anchor='middle')
 s.line(x,y,x,y+h,INK);s.line(x,y+h,x+w,y+h,INK);s.text(x+w/2,y+h+42,xlabel,12,MUTED,anchor='middle');s.text(x,y-14,ylabel,12,MUTED)
# 1. Performance with confidence intervals and sensitivity dots.
s=SVG('Sarcasm discrimination across models','Scores reveal more than default classification thresholds. Larger values are better.',h=550)
for panel,metric,title in [(0,'auroc','Across-recording discrimination · AUROC'),(1,'pair_ranking_accuracy_half_credit_ties','Within-pair ranking accuracy')]:
 x=225+panel*560;w=330;s.text(x,119,title,17,INK,'600')
 for t in [.4,.5,.6,.7,.8,.9]:
  xx=x+(t-.4)/.5*w;s.line(xx,145,xx,400,INK if t==.5 else GRID,1,'4 4' if t==.5 else '');s.text(xx,426,f'{t:.1f}',12,MUTED,anchor='middle')
 for i,m in enumerate(models):
  y=175+i*66;v=summary[key(m)][metric];lo,hi=summary[f'{m}/primary_all/sentence_bootstrap_95pct'][metric];v80=summary[key(m,'primary_uninspected')][metric]
  if panel==0:s.text(44,y+5,names[i],16,INK,'500')
  s.line(x+(lo-.4)/.5*w,y,x+(hi-.4)/.5*w,y,colors[i],4);s.circle(x+(v-.4)/.5*w,y,7,colors[i]);s.circle(x+(v80-.4)/.5*w,y+14,4,BG,colors[i]);s.text(x+w+12,y+4,f'{v:.3f}',14,colors[i],'600')
s.text(225,468,'● Core estimate + 95% sentence-bootstrap interval    ○ 80 non-pilot pairs',13,MUTED)
s.save('01-performance')
# ROC curves exact ties processed together.
s=SVG('How well do scores separate the two meanings?','ROC curves use all 168 clips. Qwen and Voxtral scores average both answer orders.',h=640)
x,y,w,h=95,133,620,420;axes(s,x,y,w,h,'False positive rate','True positive rate');s.line(x,y+h,x+w,y, MUTED,1,'5 5')
for i,m in enumerate(models):
 vals=sorted([(records[m][rid],g['label']=='sarcastic') for rid,g in gold.items()],reverse=True);tp=fp=0;pts=[(x,y+h)];j=0
 while j<len(vals):
  k=j
  while k<len(vals) and vals[k][0]==vals[j][0]:tp+=vals[k][1];fp+=not vals[k][1];k+=1
  pts.append((x+fp/84*w,y+h-tp/84*h));j=k
 s.path(pts,colors[i],3);s.circle(795,175+i*68,6,colors[i]);s.text(813,180+i*68,names[i],17,INK,'500');s.text(813,203+i*68,f'AUROC {summary[key(m)]["auroc"]:.3f}',14,MUTED)
s.save('02-roc')
# paired score scatter across four panels.
s=SVG('Does the sarcastic delivery score higher?','Each dot is one same-speaker, same-sentence pair. Above the diagonal is correct.',h=550)
for i,m in enumerate(models):
 x=65+i*295;y=160;w=225;h=225;lim=1 if m in ['qwen','voxtral'] else min(1,math.ceil(max(records[m].values())*10)/10)
 s.text(x,120,names[i],18,colors[i],'600');axes(s,x,y,w,h,'Genuine clip score','Sarcastic clip score',lim);s.line(x,y+h,x+w,y,INK,1,'4 4')
 for r in pairrows:
  xx=records[m][r['genuine_recording']];yy=records[m][r['sarcastic_recording']];s.circle(x+xx/lim*w,y+h-yy/lim*h,4,colors[i] if yy>xx else '#ba6c64',opacity=.65)
 wins=sum(r[m+'_rank_correct'] for r in pairrows);s.text(x,455,f'{wins}/84 pairs correctly ranked',14,INK,'500')
s.text(65,495,'Axes are scaled per model. Score magnitudes are not comparable between models.',13,MUTED);s.save('03-pair-scores')
# Error map with pair review IDs and complete CSV.
s=SVG('Where models agree and disagree on errors','Pair-ranking outcomes, sorted by number of models failing. Red means the genuine clip scored higher.',h=1130)
sortedrows=sorted(pairrows,key=lambda r:(r['models_rank_correct'],r['sentence_id'],r['review_id']));x=150;top=145;cw=170;rh=10
for i in range(4):s.text(x+i*cw+cw/2,121,names[i],14,INK,'600',anchor='middle')
for j,r in enumerate(sortedrows):
 y=top+j*rh
 if j%4==0 or r['models_rank_correct']==0:s.text(115,y+8,r['review_id'],9,MUTED,anchor='end')
 for i,m in enumerate(models):s.rect(x+i*cw,y,cw-5,rh-1,'#a7cebf' if r[m+'_rank_correct'] else '#d99b8d')
for k in range(5):
 yy=180+k*100;s.text(875,yy,str(failcount[k]),34,INK,'600');s.text(875,yy+23,f'pairs with {k} model'+('s' if k!=1 else '')+' failing',13,MUTED)
s.text(150,1035,'Review IDs map to sentence text and per-model margins in pair-errors.csv.',13,MUTED);s.save('04-error-map')
# Answer order probability scatters.
s=SVG('Qwen is much more sensitive to answer order','Each dot is one recording. These are conditional A/B scores, not calibrated probabilities.',h=620)
for i,m in enumerate(['qwen','voxtral']):
 x=90+i*590;y=160;w=420;h=330;s.text(x,118,names[models.index(m)],20,colors[models.index(m)],'600');axes(s,x,y,w,h,'Sarcasm score · sarcastic option first','Sarcasm score · sarcastic option second');s.line(x,y+h,x+w,y,INK,1,'4 4');s.line(x+.5*w,y,x+.5*w,y+h,MUTED,1,'2 4');s.line(x,y+.5*h,x+w,y+.5*h,MUTED,1,'2 4')
 for rid,vals in orders[m].items():s.circle(x+vals[0]*w,y+h-vals[1]*h,3.5,colors[models.index(m)],opacity=.45)
 changes=sum(p[0]!=p[1] for p in preds[m].values());s.text(x,563,f'{changes}/168 generated answers changed meaning ({changes/168:.1%})',15,INK,'600')
s.save('05-option-order')
print(json.dumps({'failure_counts':dict(failcount),'all_fail':analysis['all_models_fail'],'confusions':confusions,'hard_repeated_sentences':[r for r in sentence_rows if r['pairs']>=2][:8]},indent=2))

# Classification errors using the provider labels or generated answers.
s=SVG('Most default decisions favor the genuine class','Each row uses the existing decision rule. No threshold was fitted to these data.',h=630)
labels6=[('resonance1',0,'Resonance 1'),('resonance2',0,'Resonance 2'),('qwen',0,'Qwen · sarcastic option first'),('qwen',1,'Qwen · sarcastic option second'),('voxtral',0,'Voxtral · sarcastic option first'),('voxtral',1,'Voxtral · sarcastic option second')]
x=390;w=650
for t in [0,.25,.5,.75,1]:
 xx=x+t*w;s.line(xx,135,xx,505);s.text(xx,535,f'{t:.0%}',12,MUTED,anchor='middle')
for i,(m,o,title) in enumerate(labels6):
 y=165+i*61;v=confusions[f'{m}/{o}'];recall=v['sarcastic_as_sarcastic']/84;specificity=v['genuine_as_genuine']/84;s.text(44,y+4,title,15,INK);s.line(x+recall*w,y,x+specificity*w,y,GRID,4);s.circle(x+recall*w,y,6,'#cf795e');s.circle(x+specificity*w,y,6,'#31888b');s.text(x+recall*w,y-12,f'{recall:.1%}',12,'#b76044',anchor='middle');s.text(x+specificity*w,y+23,f'{specificity:.1%}',12,'#247f83',anchor='middle')
s.circle(395,575,5,'#cf795e');s.text(408,579,'Sarcastic clips correctly identified',13,MUTED);s.circle(745,575,5,'#31888b');s.text(758,579,'Genuine clips correctly identified',13,MUTED);s.save('06-classification-bias')
