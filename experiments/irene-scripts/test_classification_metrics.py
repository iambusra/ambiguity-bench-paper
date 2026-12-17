import unittest
import classification_metrics as cm


def rows(gold, predictions, group='x'):
    return [dict(label=y,prediction=p,recording_id=str(i),item=group)
            for i,(y,p) in enumerate(zip(gold,predictions))]


class ClassificationMetricsTests(unittest.TestCase):
    def test_extreme_majority_cannot_earn_high_macro_f1(self):
        r=rows(['r1']*95+['r2']*5,['r1']*100)
        s=cm.metrics(r)
        self.assertEqual(s['accuracy'],.95)
        self.assertEqual(s['balanced_accuracy'],.5)
        self.assertAlmostEqual(s['macro_f1'],95/195)
        self.assertEqual(s['per_label']['r2']['recall'],0)

    def test_all_invalid_outputs_keep_all_support(self):
        s=cm.metrics(rows(['r1']*7+['r2']*3,[None]*10))
        self.assertEqual(s['trials'],10)
        self.assertEqual(s['balanced_accuracy'],0)
        self.assertEqual(s['macro_f1'],0)
        self.assertEqual(s['confusion'],[[0,0,7],[0,0,3]])

    def test_invalid_is_false_negative_not_extra_gold_class(self):
        s=cm.metrics(rows(['r1','r1','r2','r2'],['r1',None,'r1','r2']))
        self.assertEqual(s['confusion'],[[1,0,1],[1,1,0]])
        self.assertAlmostEqual(s['macro_f1'],(.5+2/3)/2)
        self.assertEqual(s['balanced_accuracy'],.5)
        self.assertEqual(s['prediction_distribution']['invalid'],.25)

    def test_pooled_semantic_labels_ignore_display_letter(self):
        r=[dict(label='r1',prediction='r1',order=0,display='A'),
           dict(label='r1',prediction='r1',order=1,display='B'),
           dict(label='r2',prediction='r2',order=0,display='B'),
           dict(label='r2',prediction='r2',order=1,display='A')]
        self.assertEqual(cm.metrics(r)['macro_f1'],1)
        self.assertEqual(cm.metrics(r)['balanced_accuracy'],1)

    def test_item_majorities_can_hide_inside_good_global_f1(self):
        r=rows(['r1']*9+['r2'],['r1']*10,'a')
        r+=rows(['r1']+['r2']*9,['r2']*10,'b')
        self.assertAlmostEqual(cm.metrics(r)['macro_f1'],.9)
        self.assertEqual(cm.within_groups(r,lambda x:x['item'])['balanced_accuracy'],.5)

    def test_one_label_groups_excluded_with_visible_coverage(self):
        r=rows(['r1','r2'],['r1','r2'],'mixed')+rows(['r1']*10,['r1']*10,'single')
        s=cm.within_groups(r,lambda x:x['item'])
        self.assertEqual((s['total_groups'],s['both_label_groups'],s['excluded_one_label_groups']),(2,1,1))
        self.assertEqual(s['eligible_recordings'],2)
        self.assertEqual(s['balanced_accuracy'],1)

    def test_majority_baseline_selects_true_majority(self):
        s=cm.baselines(rows(['r1']+['r2']*4,['r1']*5))
        self.assertEqual(s['majority_label'],'r2')
        self.assertEqual(s['majority']['accuracy'],.8)
        self.assertEqual(s['majority']['balanced_accuracy'],.5)

    def test_label_swap_and_uniform_scaling_leave_averages_unchanged(self):
        original=cm.from_confusion([[19,3,1],[9,7,2]])
        swapped=cm.from_confusion([[7,9,2],[3,19,1]])
        scaled=cm.from_confusion([[9.5,1.5,.5],[4.5,3.5,1]])
        for field in ('accuracy','balanced_accuracy','macro_f1','weighted_f1'):
            self.assertAlmostEqual(original[field],swapped[field])
            self.assertAlmostEqual(original[field],scaled[field])


if __name__=='__main__': unittest.main()
