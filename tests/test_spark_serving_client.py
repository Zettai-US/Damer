"""Streaming accounting and failure handling without a serving dependency."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('spark_serving',Path(__file__).resolve().parents[1]/'workloads/spark_fabric/bench_serving.py')
client=importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class ServingClientTest(unittest.TestCase):
    def run_request(self, events, count=1):
        connections=[]

        class Connection:
            def __init__(self,*args,**kwargs):
                connections.append(self)
                self.lines=iter([line for event in events for line in
                                 [b'data: '+(event.encode() if isinstance(event,str) else json.dumps(event).encode())+b'\n', b'\n']])
                self.status=200
                self.closed=False

            def request(self,method,target,body,headers):
                self.body=json.loads(body)
                self.headers=headers

            def getresponse(self):
                return self

            def readline(self):
                return next(self.lines,b'')

            def close(self):
                self.closed=True

        args=SimpleNamespace(url='http://example.test/v1/chat/completions',timeout=5,
                             served_name='endpoint',output_tokens=256,seed=0,api_key_env='SERVING_TEST_KEY')
        with patch.dict(os.environ,{'SERVING_TEST_KEY':'private-test-value'}),patch.object(client.http.client,'HTTPConnection',Connection):
            rows=[client.request(args,'Prompt',1,i) for i in range(count)]
        self.assertTrue(all(c.closed for c in connections))
        self.assertTrue(all(c.headers['Authorization']=='Bearer private-test-value' for c in connections))
        self.assertNotIn('private-test-value',json.dumps(rows))
        return rows,connections

    def test_usage_controls_token_accounting_and_connections_are_unique(self):
        rows,connections=self.run_request([
            {'choices':[{'delta':{'role':'assistant'},'finish_reason':None}]},
            {'choices':[{'delta':{'reasoning_content':'First'},'finish_reason':None}]},
            {'choices':[{'delta':{'content':'Several output tokens in one chunk'},'finish_reason':'length'}]},
            {'choices':[],'usage':{'completion_tokens':17,'prompt_tokens':1000}},'[DONE]'],count=2)
        self.assertNotEqual(rows[0]['nonce'],rows[1]['nonce'])
        self.assertEqual(len(connections),2)
        for row in rows:
            self.assertTrue(row['valid'])
            self.assertEqual(row['usage']['completion_tokens'],17)
            self.assertEqual(row['tpot_ns'],(row['last_generation_ns']-row['ttft_ns'])/16)
            self.assertEqual(row['standard_tpot_ns'],(row['end_to_end_ns']-row['ttft_ns'])/16)
            self.assertTrue(row['request']['messages'][0]['content'].startswith('Request nonce '))

    def test_stream_error_is_invalid_despite_successful_http_and_done(self):
        rows,_=self.run_request([{'error':{'code':'500','message':'stream failure'}},'[DONE]'])
        self.assertFalse(rows[0]['valid'])
        self.assertIsNone(rows[0]['ttft_ns'])
        self.assertIsNone(rows[0]['output_tokens_per_second'])

    def test_missing_usage_keeps_tpot_unavailable(self):
        rows,_=self.run_request([{'choices':[{'delta':{'content':'Response'},'finish_reason':'stop'}]},'[DONE]'])
        self.assertTrue(rows[0]['valid'])
        self.assertIsNone(rows[0]['tpot_ns'])
        self.assertIsNone(rows[0]['output_tokens_per_second'])

    def test_inconsistent_reasoning_usage_preserves_latency_only(self):
        rows,_=self.run_request([
            {'choices':[{'delta':{'reasoning_content':'Response'},'finish_reason':'length'}]},
            {'choices':[],'usage':{'completion_tokens':32,'completion_tokens_details':{'reasoning_tokens':37}}},'[DONE]'])
        row=rows[0]
        self.assertTrue(row['valid'])
        self.assertFalse(row['token_usage_consistent'])
        self.assertIsNotNone(row['ttft_ns'])
        for metric in ('tpot_ns','standard_tpot_ns','output_tokens_per_second','decode_tokens_per_second'):
            self.assertIsNone(row[metric])

    def test_missing_done_is_invalid(self):
        rows,_=self.run_request([{'choices':[{'delta':{'content':'Response'},'finish_reason':'stop'}]}])
        self.assertFalse(rows[0]['valid'])


if __name__=='__main__':
    unittest.main()
