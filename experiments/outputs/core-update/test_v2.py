import json, pathlib, tempfile, unittest, sys, types, shutil
from unittest.mock import patch
from types import SimpleNamespace
import experiment as e
ORIGINAL=e.ROOT
BASE=ORIGINAL.parent/'sarcasm-cluster'
RESULTS=ORIGINAL.parent.parent/'work/cluster-pilot-results'
class Tests(unittest.TestCase):
 def test_auc_and_ties(self):
  self.assertEqual(e.auc([0,1],[0,1]),1)
  self.assertEqual(e.auc([0,1],[1,0]),0)
  self.assertEqual(e.auc([0,1],[.5,.5]),.5)
 def test_metrics(self):
  g=[{'id':'a','pair':'pair','label':'genuine'},{'id':'b','pair':'pair','label':'sarcastic'}]
  items=list(zip(g,[{'prediction':'genuine','sarcasm_score':.1},{'prediction':'genuine','sarcasm_score':.2}]))
  m=e.metrics(items);self.assertEqual(m['accuracy_invalid_as_wrong'],.5);self.assertEqual(m['both_correct_pair_accuracy'],0);self.assertEqual(m['auroc'],1);self.assertEqual(m['pair_ranking_accuracy_half_credit_ties'],1)
 def test_core_membership(self):
  core=e.read(ORIGINAL/'data/core.json');gold=e.read(BASE/'data/gold.json');pilot=set(e.read(BASE/'data/pilot.json'))
  self.assertEqual(len(core),168);self.assertEqual(len(set(core)),168)
  self.assertEqual(set(core),{g['id'] for g in gold if g['split']=='primary'})
  self.assertEqual(len(set(core)-pilot),160)
 def test_budget_fits_full_run(self):
  self.assertLess(352*e.reservation(5),50)
  self.assertGreater(352*e.reservation(120),50) # Long clips must still hit the cap.
 def test_cached_reuse_and_budget_migration_without_posts(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=pathlib.Path(tmp);shutil.copytree(BASE/'data',root/'data');shutil.copytree(RESULTS,root/'results')
   old_bytes=(root/'results/oruk-ledger.json').read_bytes()
   metadata={r['id']:{'prepared_sha256':r['audio_sha256'],'seconds':r['raw']['duration']} for r in [e.read(p) for p in (root/'results/resonance1').glob('*.json')]}
   class Response:
    def __init__(self,obj):self.obj=obj
    def json(self):return self.obj
    def raise_for_status(self):pass
   class Session:
    def __init__(self):self.headers={}
    def get(self,url,**kw):return Response({'approved':True} if url.endswith('/access') else e.read(RESULTS/'pricing-resonance1.json'))
    def post(self,*a,**kw):raise AssertionError('Cached responses must never be resent')
   requests=types.SimpleNamespace(Session=Session,RequestException=Exception)
   with patch.object(e,'ROOT',root),patch.object(e,'validate_audio',return_value=metadata),patch.dict(sys.modules,{'requests':requests}),patch.dict('os.environ',{'ORUK_API_KEY':'test-placeholder'}):
    e.oruk(SimpleNamespace(model='resonance1',scope='pilot'));e.oruk(SimpleNamespace(model='resonance2',scope='pilot'))
   self.assertEqual(old_bytes,(root/'results/oruk-ledger.json').read_bytes())
   ledger=e.read(root/'results/oruk-ledger-v2.json');self.assertEqual(len(ledger['requests']),32)
   self.assertLess(sum(x['reserved_usd'] for x in ledger['requests']),1)
   self.assertEqual(ledger['cap_usd'],50)
 def test_scoring_saved_oruk_and_synthetic_order_scores(self):
  import contextlib,io
  with tempfile.TemporaryDirectory() as tmp:
   root=pathlib.Path(tmp);shutil.copytree(BASE/'data',root/'data');shutil.copy(ORIGINAL/'data/core.json',root/'data/core.json');shutil.copytree(RESULTS,root/'results')
   pilot=set(e.read(root/'data/pilot.json'))
   for g in e.read(root/'data/gold.json'):
    if g['id'] not in pilot:continue
    for model in ['qwen','voxtral']:
     for order in [0,1]:
      score=.9 if g['label']=='sarcastic' else .1
      label_order=['sarcastic','genuine'] if order==0 else ['genuine','sarcastic']
      a=score if order==0 else 1-score
      audio=e.read(root/'results/resonance1'/f"{g['id']}.json")['audio_sha256']
      e.save(root/'results/v2'/model/f"{g['id']}-{order}.json",{'id':g['id'],'model':model,'order':order,'protocol':e.PROTOCOL,'prediction':g['label'],'raw_text':'AB'[label_order.index(g['label'])],'sarcasm_score':score,'answer_probabilities':{'A':a,'B':1-a},'answer_token_mass':.9,'checkpoint_revision':e.REVISIONS[model],'audio_sha256':audio,'audio_input_shapes':{'input_features':[1,128,3000],'feature_attention_mask':[1,3000]}})
   with patch.object(e,'ROOT',root),contextlib.redirect_stdout(io.StringIO()):e.score(SimpleNamespace(scope='pilot'))
   summary=e.read(root/'results/summary-v2-pilot.json')
   self.assertEqual(summary['resonance1/primary_all/order-None']['accuracy_invalid_as_wrong'],.5)
   self.assertEqual(summary['qwen/primary_all/main_order_averaged_score']['auroc'],1)
   self.assertEqual(summary['qwen/primary_all/main_order_averaged_score']['semantic_order_consistency'],1)
 def test_qwen_argument_and_fail_fast_present(self):
  source=(ORIGINAL/'experiment.py').read_text();self.assertIn('audio=[wave]',source);self.assertNotIn('audios=[wave]',source)
  self.assertIn("'input_features' not in inputs",source)
if __name__=='__main__':unittest.main()
