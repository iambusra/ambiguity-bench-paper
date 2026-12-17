import unittest,json,collections
from experiment import parse_answer,parse_oruk,selected,ROOT,reservation
class ProtocolTests(unittest.TestCase):
 def test_order_mapping_and_invalid(self):
  self.assertEqual(parse_answer('A',['sarcastic','genuine']),'sarcastic')
  self.assertEqual(parse_answer('A.',['genuine','sarcastic']),'genuine')
  for text in ['A or B','The answer is A','', 'sarcastic']:self.assertIsNone(parse_answer(text,['sarcastic','genuine']))
 def test_unselected_score_is_preserved(self):
  p,s=parse_oruk('resonance1',{'styles':[],'segments':[{'scores':{'sarcastic':.2}},{'scores':{'sarcastic':.3}}]})
  self.assertEqual(p,'genuine');self.assertEqual(s,.3)
 def test_resonance2(self):
  self.assertEqual(parse_oruk('resonance2',{'labels':[{'label':'sarcastic','score':.8}],'scores':{'sarcastic':.8}}),('sarcastic',.8))
  self.assertEqual(parse_oruk('resonance2',{'abstained':True}),(None,None))
 def test_budget_reservations(self):
  self.assertEqual(reservation(.2),1)
  self.assertEqual(reservation(120),2)
  self.assertEqual(32*reservation(5),32)
  with self.assertRaises(ValueError):reservation(0)
 def test_frozen_selection(self):
  g=json.loads((ROOT/'data/gold.json').read_text());self.assertEqual(len(g),388)
  self.assertEqual(sum(x['split']=='primary' for x in g),168)
  groups=collections.defaultdict(list)
  for x in g:groups[x['pair']].append(x)
  self.assertEqual(len(groups),194)
  for values in groups.values():self.assertEqual({v['label'] for v in values},{'genuine','sarcastic'})
  self.assertEqual(len(selected('pilot')),16)
  pilot=set(json.loads((ROOT/'data/pilot.json').read_text()))
  self.assertEqual(collections.Counter(x['split'] for x in g if x['id'] in pilot),{'primary':8,'secondary':8})
if __name__=='__main__':unittest.main()
