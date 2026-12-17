import csv
import io
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from apply_listening_exclusions_20260909 import PARENT,approved_decisions,filter_csv

APPROVED = {f"synthetic_{i}.wav": "synthetic_review_reason" for i in range(7)}


class ListeningExclusionTests(unittest.TestCase):
    def data(self):
        return {'hf_revision':PARENT,'applied_to_hf':False,'decisions':{
            str(i):{'hf_path':'audio/'+name,'decision':'exclude','reason':reason}
            for i,(name,reason) in enumerate(APPROVED.items())}}

    def test_exact_approved_set(self):
        value=self.data()
        value['decisions']['keep']={'hf_path':'keep.wav','decision':'keep'}
        self.assertEqual(len(approved_decisions(value, APPROVED)),7)

    def test_changed_target_and_reason_blocked(self):
        for key,value in (('hf_path','other.wav'),('reason','different'),('decision','keep')):
            data=self.data();data['decisions']['0'][key]=value
            with self.assertRaises(ValueError):approved_decisions(data, APPROVED)

    def test_csv_retains_labels_exactly_and_matches_full_paths(self):
        data=b'file_name,text,interpretation\r\naudio/a.wav,"hello, world","line one\nline two"\r\naudio/b.wav,other,meaning\r\n'
        out,removed=filter_csv(data,'native',{'data/native/audio/b.wav'})
        rows=list(csv.DictReader(io.StringIO(out.decode())))
        self.assertEqual(rows,[{'file_name':'audio/a.wav','text':'hello, world','interpretation':'line one\nline two'}])
        self.assertEqual(len(removed),1)
        out,removed=filter_csv(data,'non_native',{'data/native/audio/b.wav'})
        self.assertEqual(len(list(csv.DictReader(io.StringIO(out.decode())))),2)
        self.assertEqual(removed,[])


if __name__=='__main__':unittest.main()
