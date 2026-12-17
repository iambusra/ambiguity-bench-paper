"""Streaming storage and range-reader tests. Real Parquet test is optional locally."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from test_unified_bench import b
from test_balanced_pilot import sample_data
from hf_audio_stream import HFAudioStream, AudioBytes


def row(data=b'clip-a',index=0):
    return {'audio_bytes':len(data),'audio_sha256':hashlib.sha256(data).hexdigest(),
            'audio_locator':{'format':'parquet_row','path':'data/test.parquet','row_index':index},
            'mime_type':'audio/wav'}


class ReaderTests(unittest.TestCase):
    def test_range_file_no_disk_cache_and_single_group_reuse(self):
        opened=[];reads=[];handles=[]
        class FS:
            def open(self,*a,**kw):
                opened.append((a,kw));handle=io.BytesIO(b'fake-range-source');handles.append(handle);return handle
        class Column:
            def __getitem__(self,i):return NS(as_py=lambda:{'bytes':[b'clip-a',b'clip-b'][i]})
        class Parquet:
            def __init__(self,*a,**kw):
                self.metadata=NS(num_row_groups=1,row_group=lambda n:NS(num_rows=2,num_columns=1,
                    column=lambda i:NS(path_in_schema='audio.bytes',total_uncompressed_size=100)))
            def read_row_group(self,*a,**kw):
                reads.append((a,kw))
                class Table:
                    nbytes=100
                    def __getitem__(self,key):return Column()
                return Table()
            def close(self):pass
        parquet=NS(ParquetFile=Parquet)
        modules={'huggingface_hub':NS(HfFileSystem=FS),'pyarrow':NS(parquet=parquet),'pyarrow.parquet':parquet}
        with tempfile.TemporaryDirectory() as temp,contextlib.chdir(temp),patch.dict(sys.modules,modules):
            reader=HFAudioStream('org/data','a'*40)
            self.assertEqual(reader.read(row()),b'clip-a')
            self.assertEqual(reader.read(row(b'clip-b',1)),b'clip-b')
            self.assertEqual(len(reads),1)
            self.assertEqual(opened[0][1]['cache_type'],'none')
            self.assertIn('@'+'a'*40+'/',opened[0][0][0])
            self.assertEqual(list(Path(temp).rglob('*')),[])
            reader.close();self.assertTrue(handles[0].closed)

    def test_clip_bound_rejects_before_opening_network(self):
        reader=HFAudioStream('org/data','rev',max_clip_bytes=1)
        with patch.object(reader,'_open',side_effect=AssertionError('Must reject before network')):
            with self.assertRaisesRegex(ValueError,'clip bound'):reader.read(row())

    def test_oversized_row_group_rejected_before_audio_allocation(self):
        reader=HFAudioStream('org/data','rev',max_group_bytes=2)
        reader._parquet=NS(metadata=NS(num_row_groups=1,row_group=lambda n:NS(num_rows=1,num_columns=1,
            column=lambda i:NS(path_in_schema='audio.bytes',total_uncompressed_size=100))),read_row_group=lambda *a,**kw:self.fail('Must not allocate oversized group'))
        with patch.object(reader,'_open'):
            with self.assertRaisesRegex(ValueError,'RAM bound'):reader.read(row())
        self.assertIsNone(reader._table)


class StreamingLifecycleTests(unittest.TestCase):
    def test_prepare_stream_stores_selection_only_and_run_keeps_audio_in_memory(self):
        rows,legacy=sample_data()
        class Reader:
            def __init__(self,*a,**kw):pass
            def read(self,row):return b'encoded audio'
            def close(self):pass
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'stream-results'
            argv=['unified_bench.py','--scope','pilot','--models','gpt-audio-1.5','--out',str(out)]
            sf=NS(write=lambda buffer,*a,**kw:buffer.write(b'converted audio'))
            with patch.object(b,'load_data',return_value=(rows,legacy)),patch.object(b,'prepare_audio',side_effect=AssertionError('No permanent audio cache')),patch.object(b,'decode_wave',return_value=[0.]*1600),patch.dict(sys.modules,{'soundfile':sf}),patch('hf_audio_stream.HFAudioStream',Reader),contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys,'argv',argv+['--mode','prepare']):b.main()
                self.assertTrue((out/'selection.json').exists())
                self.assertFalse((out/'prepared-audio').exists())
                with patch.object(b,'Hosted') as factory:
                    def answer(prompt,audio,mime,task):
                        if audio is not None:self.assertIsInstance(audio,AudioBytes)
                        return {'answer':'A','finished':True,'model_version':'fixture','http_status':200}
                    factory.return_value.side_effect=answer
                    with patch.object(sys,'argv',argv+['--mode','run','--require-complete']):b.main()
                with patch.object(sys,'argv',argv+['--mode','check']):b.main()
                self.assertEqual(b.read(out/'gpt-audio-1.5/readiness.json')['valid_trials'],108)
                self.assertFalse(any(p.suffix in ('.wav','.mp3','.parquet') for p in out.rglob('*')))
                self.assertFalse((out/'prepared-audio').exists())

    def test_stream_is_default_and_offline_stream_run_is_rejected(self):
        with patch.object(sys,'argv',['unified_bench.py','--mode','run','--models','qwen','--scope','pilot','--out','unused','--offline']),contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):b.main()

    def test_stream_reader_closed_when_inference_fails(self):
        rows,legacy=b.pilot_sample(*sample_data());cases=b.make_cases(rows,legacy,b.TRACKS)
        reader=NS(close=lambda:None)
        with tempfile.TemporaryDirectory() as temp,patch.object(b,'STREAM_READER',reader),patch.object(b,'_execute_model',side_effect=RuntimeError('failed model call')),patch.object(reader,'close') as close:
            with self.assertRaises(RuntimeError):b.execute_model('qwen',cases,NS(out=Path(temp)),'fixture')
            close.assert_called_once();self.assertIsNone(b.STREAM_READER)


class RealParquetTests(unittest.TestCase):
    def test_seekable_http_ranges_read_real_parquet_without_storing_it(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('Optional real-Arrow test; run with pyarrow installed')
        import http.server,threading,urllib.request
        rows=[{'audio':{'bytes':f'clip-{i}'.encode(),'path':None},'padding':os.urandom(200_000)} for i in range(4)]
        output=pa.BufferOutputStream();pq.write_table(pa.Table.from_pylist(rows),output,row_group_size=2,compression='NONE')
        payload=output.getvalue().to_pybytes();requests=[]
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_HEAD(self):
                self.send_response(200);self.send_header('Content-Length',str(len(payload)));self.end_headers()
            def do_GET(self):
                header=self.headers.get('Range');requests.append(header)
                if not header:self.send_error(400,'Ranges required');return
                start,end=map(int,header.removeprefix('bytes=').split('-'))
                data=payload[start:end+1]
                self.send_response(206);self.send_header('Content-Length',str(len(data)))
                self.send_header('Content-Range',f'bytes {start}-{end}/{len(payload)}');self.end_headers();self.wfile.write(data)
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        url=f'http://127.0.0.1:{server.server_port}/data.parquet'
        class RangeFile(io.RawIOBase):
            def __init__(self):self.pos=0
            def readable(self):return True
            def seekable(self):return True
            def tell(self):return self.pos
            def seek(self,offset,whence=0):
                self.pos=offset if whence==0 else self.pos+offset if whence==1 else len(payload)+offset
                return self.pos
            def read(self,size=-1):
                if size<0:raise AssertionError('Unbounded read')
                end=min(self.pos+size,len(payload))
                if end<=self.pos:return b''
                req=urllib.request.Request(url,headers={'Range':f'bytes={self.pos}-{end-1}'})
                with urllib.request.urlopen(req) as response:data=response.read()
                self.pos=end;return data
        class FS:
            def open(self,*a,**kw):return RangeFile()
        try:
            with tempfile.TemporaryDirectory() as temp,contextlib.chdir(temp),patch.dict(sys.modules,{'huggingface_hub':NS(HfFileSystem=FS)}):
                reader=HFAudioStream('org/repo','a'*40)
                self.assertEqual(reader.read(row(b'clip-0',0)),b'clip-0')
                first=len(requests)
                self.assertEqual(reader.read(row(b'clip-1',1)),b'clip-1')
                self.assertEqual(len(requests),first)
                self.assertEqual(reader.read(row(b'clip-2',2)),b'clip-2')
                self.assertEqual(list(Path(temp).rglob('*')),[])
                reader.close()
            self.assertTrue(all(requests))
            received=sum(int(v.split('-')[1])-int(v.split('=')[1].split('-')[0])+1 for v in requests)
            self.assertLess(received,len(payload))
        finally:
            server.shutdown();server.server_close();thread.join()


if __name__=='__main__':unittest.main()
