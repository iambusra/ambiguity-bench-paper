import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import launch_full as launch
from answer_parsing import POLICY


class FullQualificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        checks={}
        for n in ['unified_bench.py','hf_audio_stream.py','answer_parsing.py']:
            (self.root/n).write_text(n);checks[n]=hashlib.sha256(n.encode()).hexdigest()
        manifest={'script_sha256':checks['unified_bench.py'],'audio_reader_sha256':checks['hf_audio_stream.py'],
                  'answer_parsing':{'source_sha256':checks['answer_parsing.py']}}
        self.evidence=dict(model_key='qwen2.5-omni',expected_trials=108,valid_trials=108,
                           unique_requests=100,eos_finished_requests=100,audio_features_verified=True,manifest=manifest)
        self.path=self.root/'qualified-pilots/qwen2.5-omni.json';self.path.parent.mkdir()
        self.save()
    def save(self):self.path.write_text(json.dumps(self.evidence))
    def test_passed_pilot_and_identical_inference_source_accepted(self):
        launch.verify_qualification(self.root,'qwen2.5-omni')
    def test_changed_inference_source_rejected(self):
        (self.root/'unified_bench.py').write_text('changed')
        with self.assertRaisesRegex(ValueError,'differs'):launch.verify_qualification(self.root,'qwen2.5-omni')
    def test_missing_evidence_rejected(self):
        self.path.unlink()
        with self.assertRaisesRegex(ValueError,'missing'):launch.verify_qualification(self.root,'qwen2.5-omni')
    def test_failed_pilot_rejected(self):
        self.evidence['valid_trials']=107;self.save()
        with self.assertRaisesRegex(ValueError,'incomplete'):launch.verify_qualification(self.root,'qwen2.5-omni')
    def test_existing_baseline_models_keep_their_launcher_behavior(self):
        launch.verify_qualification(self.root,'qwen')
        launch.verify_qualification(self.root,'voxtral')

    def phi4_evidence(self):
        self.evidence['model_key'] = 'phi4'
        self.evidence['rescoring'] = {
            'parsing_policy': POLICY,
            'source_manifests': {'phi4': self.evidence['manifest']},
            'metric_source_sha256': self.evidence['manifest']['script_sha256'],
            'parser_sha256': hashlib.sha256(b'revised parser').hexdigest(),
            'source_receipt_sha256': {'phi4': {str(i): 'a'*64 for i in range(100)}},
        }
        (self.root/'answer_parsing.py').write_bytes(b'revised parser')
        self.path = self.root/'qualified-pilots/phi4.json'
        self.save()

    def test_phi4_allows_only_the_recorded_offline_parser_revision(self):
        self.phi4_evidence()
        launch.verify_qualification(self.root,'phi4')
        (self.root/'answer_parsing.py').write_text('different parser')
        with self.assertRaisesRegex(ValueError,'differs'):
            launch.verify_qualification(self.root,'phi4')

    def test_phi4_requires_complete_rescoring_provenance(self):
        self.phi4_evidence()
        del self.evidence['rescoring']['source_receipt_sha256']['phi4']['0']
        self.save()
        with self.assertRaisesRegex(ValueError,'rescoring evidence'):
            launch.verify_qualification(self.root,'phi4')

    def test_phi4_changed_generation_source_still_rejected(self):
        self.phi4_evidence()
        (self.root/'unified_bench.py').write_text('changed model adapter')
        with self.assertRaisesRegex(ValueError,'differs'):
            launch.verify_qualification(self.root,'phi4')

    def test_phi4_previous_failed_pilot_cannot_qualify(self):
        self.phi4_evidence()
        self.evidence['valid_trials'] = 101
        self.save()
        with self.assertRaisesRegex(ValueError,'incomplete'):
            launch.verify_qualification(self.root,'phi4')


if __name__=='__main__':unittest.main()
