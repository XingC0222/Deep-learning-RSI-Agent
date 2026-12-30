from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from v2_resume import ResumeClient


class ResumeChecks(unittest.TestCase):
    def saved(self,root,truncated=False):
        source=root/'source';out=root/'out';source.mkdir();out.mkdir()
        record={'index':1,'tag':'old','request':{'prompt':'<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n',
          'n_predict':220,'temperature':0,'seed':17,'json_schema':{},'cache_prompt':True,
          'stream':False,'stop':['<|im_end|>']},'response':{'raw':'old','seconds':1.,'truncated':truncated}}
        (source/'responses.jsonl').write_text(json.dumps(record)+'\n',encoding='utf8')
        return source,out,record

    def test_prefix_then_one_new_call(self):
        with tempfile.TemporaryDirectory() as temp:
            src,out,record=self.saved(Path(temp))
            class Live:
                def __init__(self,path):self.path=path;self.count=0
                def complete(self,messages,schema,tag,max_tokens):
                    self.count+=1
                    r={**record,'index':self.count,'tag':tag,
                       'response':{'raw':'new','seconds':2.,'truncated':False}}
                    with (self.path/'responses.jsonl').open('a',encoding='utf8') as f:
                        f.write(json.dumps(r)+'\n')
                    return r['response']
            @contextmanager
            def fake_server(path,*args):
                path.mkdir();(path/'responses.jsonl').touch();yield Live(path)
            client=ResumeClient(src,out,Path(temp))
            try:
                with patch('v2_resume.server',fake_server):
                    self.assertEqual(client.complete([{'role':'user','content':'x'}],{},'old')['raw'],'old')
                    self.assertIsNone(client.live)
                    self.assertEqual(client.complete([],{},'new')['raw'],'new')
                    self.assertEqual((client.count,client.prefix_count,client.seconds),(2,1,3.))
            finally:client.close()
            records=[json.loads(s) for s in (out/'responses.jsonl').read_text(encoding='utf8').splitlines()]
            self.assertEqual([r['index'] for r in records],[1,2]);self.assertEqual(records[0],record)

    def test_modified_request_fails_before_new_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            src,out,_=self.saved(Path(temp));client=ResumeClient(src,out,Path(temp))
            try:
                with patch('v2_resume.server') as inference:
                    with self.assertRaises(AssertionError):client.complete([{'role':'user','content':'changed'}],{},'old')
                    inference.assert_not_called()
            finally:client.close()

    def test_truncated_record_is_not_treated_as_success(self):
        with tempfile.TemporaryDirectory() as temp:
            src,out,_=self.saved(Path(temp),True);client=ResumeClient(src,out,Path(temp))
            try:
                with self.assertRaisesRegex(RuntimeError,'Context truncated'):
                    client.complete([{'role':'user','content':'x'}],{},'old')
            finally:client.close()


if __name__=='__main__':unittest.main()
