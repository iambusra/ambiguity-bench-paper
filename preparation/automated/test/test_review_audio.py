import hashlib
import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from http.server import HTTPServer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_audio import Decisions, byte_range, export_decisions, handler_class, load_queue, priority


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.item={"id":"one","hf_path":"audio/one.wav","sha256":"abc"}
        self.store=Decisions(self.root/"decisions.json","revision",[self.item])

    def tearDown(self):
        self.tmp.cleanup()

    def value(self,decision="keep",reason="usable",version=0):
        return {"id":"one","decision":decision,"reason":reason,"notes":"", "expected_version":version}

    def test_save_reload_and_history(self):
        self.store.save(self.value())
        self.store.save(self.value("unsure","needs_second_listen",1))
        restored=Decisions(self.store.path,"revision",[self.item])
        self.assertEqual(restored.data["decisions"]["one"]["decision"],"unsure")
        self.assertEqual(len(restored.data["history"]),2)
        self.assertFalse(restored.data["applied_to_hf"])

    def test_reject_invalid_exclusions_and_stale_saves(self):
        for reason in ("","usable","label_uncertain","other"):
            with self.assertRaises(ValueError): self.store.save(self.value("exclude",reason))
        self.store.save(self.value())
        with self.assertRaises(RuntimeError): self.store.save(self.value())
        self.assertEqual(len(self.store.data["history"]),1)
        with self.assertRaises(ValueError): Decisions(self.store.path,"another",[self.item])

    def test_failed_disk_write_preserves_memory(self):
        from unittest.mock import patch
        with patch("review_audio.os.replace",side_effect=OSError("disk failure")):
            with self.assertRaises(OSError): self.store.save(self.value())
        self.assertEqual(self.store.data["decisions"],{})

    def test_noise_flag_is_independent_and_survives_reload_export_and_old_clients(self):
        value = self.value()
        value["noisy_but_understandable"] = True
        self.store.save(value)
        restored = Decisions(self.store.path, "revision", [self.item])
        self.assertIs(export_decisions(restored.data)["decisions"]["one"]["noisy_but_understandable"], True)
        restored.save(self.value(version=1))  # Existing open tab omits the new field.
        self.assertIs(restored.data["decisions"]["one"]["noisy_but_understandable"], True)
        self.assertEqual(restored.data["decisions"]["one"]["decision"], "keep")
        for version, noisy in ((2, False), (3, None)):
            value = self.value(version=version); value["noisy_but_understandable"] = noisy
            restored.save(value)
            self.assertIs(export_decisions(restored.data)["decisions"]["one"]["noisy_but_understandable"], noisy)

    def test_old_reviews_are_not_assessed_without_rewriting_file_or_history(self):
        self.store.save(self.value())
        data = self.store.data
        del data["decisions"]["one"]["noisy_but_understandable"]
        self.store.path.write_text(json.dumps(data))
        before = self.store.path.read_bytes()
        restored = Decisions(self.store.path, "revision", [self.item])
        self.assertIsNone(export_decisions(restored.data)["decisions"]["one"]["noisy_but_understandable"])
        self.assertEqual(restored.path.read_bytes(), before)
        self.assertEqual(restored.data["history"], data["history"])

    def test_noise_flag_rejects_strings_numbers_and_extra_fields(self):
        for noisy in ("false", 0, 1, [], {}):
            value = self.value(); value["noisy_but_understandable"] = noisy
            with self.assertRaises(ValueError): self.store.save(value)

    def test_range(self):
        self.assertEqual(byte_range(None,100),(0,99,False))
        self.assertEqual(byte_range("bytes=0-0",100),(0,0,True))
        self.assertEqual(byte_range("bytes=20-",100),(20,99,True))
        self.assertEqual(byte_range("bytes=-10",100),(90,99,True))
        for value in ("bytes=101-","bytes=-0","bytes=5-1","bytes=1-3,6-9","bad"):
            with self.assertRaises(ValueError): byte_range(value,100)

    def test_selection_and_file_validation(self):
        audio=self.root/"originals/audio";audio.mkdir(parents=True)
        (audio/"one.wav").write_bytes(b"audio")
        row={"source":"railway_snapshot","hf_path":"raw/railway/day/audio/one.wav",
             "file_sha256":hashlib.sha256(b"audio").hexdigest(),"quality_flags":["very_short","very_quiet"],
             "speaker_id":"speaker","pair_id":"pair","reading":"r1","label_status":"candidate_requires_version_confirmation"}
        report=self.root/"report.json";report.write_text(json.dumps({"rows":[row]}))
        _,queue,files=load_queue(report,self.root,self.root)
        self.assertEqual(len(queue),1);self.assertEqual(priority(row),0)
        self.assertEqual(queue[0]["interpretation"],"Interpretation unavailable")
        (audio/"one.wav").write_bytes(b"changed")
        with self.assertRaises(ValueError):load_queue(report,self.root,self.root)

    def test_http_auth_range_and_local_save(self):
        audio=self.root/"one.wav";audio.write_bytes(b"0123456789")
        server=HTTPServer(("127.0.0.1",0),handler_class([],{},self.store,"unused",0))
        port=server.server_address[1]
        server.RequestHandlerClass=handler_class([self.item],{"one":audio},self.store,"secret",port)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        def request(method,path,body=None,headers=None):
            connection=http.client.HTTPConnection("127.0.0.1",port)
            connection.request(method,path,body=body,headers=headers or {})
            response=connection.getresponse();result=(response.status,response.read(),dict(response.getheaders()))
            connection.close();return result
        try:
            self.assertEqual(request("GET","/")[0],200)
            self.assertEqual(request("GET","/api/queue")[0],403)
            self.assertEqual(request("GET","/api/queue",headers={"X-Review-Token":"secret","Host":"attacker.test"})[0],403)
            status,body,_=request("GET","/audio/one?token=secret",headers={"Range":"bytes=2-5"})
            self.assertEqual((status,body),(206,b"2345"))
            self.assertEqual(request("GET","/audio/unknown?token=secret")[0],404)
            self.assertEqual(request("GET","/audio/one?token=secret",headers={"Range":"bytes=99-"})[0],416)
            headers={"X-Review-Token":"secret","Content-Type":"application/json"}
            self.assertEqual(request("POST","/api/decision",json.dumps(self.value()),headers)[0],403)
            headers["Origin"]=f"http://127.0.0.1:{port}"
            self.assertEqual(request("POST","/api/decision",json.dumps(self.value()),headers)[0],200)
            self.assertEqual(request("POST","/api/decision",json.dumps(self.value()),headers)[0],409)
            status,body,_=request("GET","/api/export",headers=headers)
            self.assertEqual(status,200);self.assertFalse(json.loads(body)["applied_to_hf"])
        finally:
            server.shutdown();server.server_close();thread.join()


if __name__=="__main__":unittest.main()
