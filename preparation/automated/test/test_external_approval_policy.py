import json
from pathlib import Path
import sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import apply_listening_exclusions_20260909 as listening
import quarantine_unusable_20260909 as quarantine

class ExternalApprovalPolicyTest(unittest.TestCase):
 def test_listening_policy_binds_revision_hash_and_exact_target_count(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'policy.json'
   value={'source_revision':listening.PARENT,'review_sha256':listening.DECISIONS_SHA,'approved':{f'synthetic_{i}.wav':'synthetic_reason' for i in range(7)}}
   p.write_text(json.dumps(value));self.assertEqual(len(listening.load_approval_policy(p)),7)
   for key,bad in [('source_revision','0'*40),('review_sha256','0'*64),('approved',{})]:
    p.write_text(json.dumps({**value,key:bad}))
    with self.assertRaises(ValueError):listening.load_approval_policy(p)
 def test_quarantine_requires_revision_counts_and_explicit_session(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'policy.json'
   value={'source_revision':quarantine.REVISION,'session_count':22,'silent_count':3,'speaker_id':'synthetic_session'}
   p.write_text(json.dumps(value));self.assertEqual(quarantine.load_approval_policy(p),'synthetic_session')
   for key,bad in [('source_revision','0'*40),('session_count',21),('silent_count',4),('speaker_id','')]:
    p.write_text(json.dumps({**value,key:bad}))
    with self.assertRaises(ValueError):quarantine.load_approval_policy(p)

if __name__=='__main__':unittest.main()
