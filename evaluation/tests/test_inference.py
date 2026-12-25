"""Cold inference against an unlabeled catalog. All service responses are synthetic."""
from contextlib import ExitStack
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace as Item
import unittest
from unittest.mock import patch

import numpy as np

from hybridlink import pipeline, low
from tool import qwen4_api as api
from tool.json_utils import load_json, atomic_write_json
from tool.protocol import PROFILE, SEEDS, directory

ENDPOINT = dict(model_id=PROFILE['generation_request']['model'], name='PrimeIntellect | qwen/qwen4-35b-a3b',
                tag='primeintellect/flex', quantization='fp8', context_length=1048576,
                supported_parameters=[*PROFILE['generation_request'], 'response_format', 'structured_outputs',
                                      'reasoning_effort','max_tokens','seed'])


def fixture(base):
    dbs = []
    (base/'databases').mkdir(parents=True)
    for name in ('alpha','beta','gamma','delta','epsilon'):
        dbs.append(dict(db_id=name, table_names=['Orders'], column_names=[[-1,'*'],[0,'Id'],[0,'Title']],
                        column_descriptions=['','','Title of item'], column_types=['','int','text'],
                        primary_keys=[1], foreign_keys=[], sample_rows={}))
        db = sqlite3.connect(base/'databases'/f'{name}.sqlite')
        db.execute('create table Orders (Id integer primary key, Title text)')
        db.close()
    atomic_write_json(base/'db_info.json', dbs)
    atomic_write_json(base/'summaries.json',{d['db_id']:d['db_id']+' orders' for d in dbs})
    atomic_write_json(base/'questions.json',[dict(id='unseen',question='Find orders')])
    return dict(input_dir=base)


class Tokenizer:
    eos_token_id = 9
    def encode(self, text, **kw):
        return list(map(ord,text))

    def decode(self, ids):
        if ids == [1]:
            return '</think>'
        return ''.join(map(chr,ids)) if ids[0] >= 65 else 'effort is set to low. assistant\n<think>'

    def convert_tokens_to_ids(self, token):
        return 1

    def apply_chat_template(self, *args, **kwargs):
        return [2,3]


class Scorer:
    def __init__(self):
        self.llm_engine = Item(engine_core=Item(shutdown=lambda:None),add_request=lambda key:None, step=lambda:[self.out])

    def generate(self, prompts, sampling_params, **kw):
        self.llm_engine.add_request('test')
        scores = {k:Item(logprob=float(i*10)) for i,k in enumerate(sampling_params[0].logprob_token_ids)}
        answer = Item(token_ids=[1,65],logprobs=[None,scores],finish_reason='stop')
        self.out = Item(request_id='test',finished=True,outputs=[answer],**prompts[0])
        return self.llm_engine.step()


def model(answers, calls):
    def send(body):
        calls.append(body)
        return dict(provider='PrimeIntellect',model=body['model'], id='test',
                    usage=dict(prompt_tokens=10,completion_tokens=3),
                    choices=[dict(finish_reason='stop',message=dict(content=next(answers)))])
    return type('Transport',(),{
        'close':staticmethod(lambda:None), '__call__':staticmethod(send)})()


def vectors(texts):
    result = np.zeros((len(texts),1024),dtype=np.float32)
    result[:,0] = 1.
    return result


class ColdStart(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.options = fixture(self.root/'data')
        self.calls = []
        stack.enter_context(patch.dict(os.environ,OPENROUTER_API_KEY='test'))
        stack.enter_context(patch.object(api, 'credentials', return_value='offline'))
        stack.enter_context(patch('tool.dense.enable_cuda'))
        stack.enter_context(patch('hybridlink.index.encoder',return_value=vectors))
        stack.enter_context(patch('hybridlink.engine.encoder',return_value=vectors))
        stack.enter_context(patch.object(api,'tokenizer_for',return_value=Tokenizer()))
        stack.enter_context(patch.object(low,'load_engine',side_effect=Scorer))
        stack.enter_context(patch.object(api,'Transport',return_value=model(iter(['["Orders"]','[]']),self.calls)))

    def stage(self, stage):
        pipeline.worker(stage,self.root,'BIRD','hybrid_link',SEEDS[:1],self.options,1,ENDPOINT)

    def test_cold_and_resume(self):
        for repeat in range(2):
            for stage in ('retrieve','rerank','predict'):
                self.stage(stage)
        folder = directory('BIRD','hybrid_link',SEEDS[0],root=self.root)
        row, = load_json(folder/'prediction.json')['predictions']
        self.assertEqual(row['status'],'success')
        self.assertEqual(row['id'],'unseen')
        self.assertEqual(len(self.calls),2)
        options = load_json(folder.parent/'routing/candidates.json')[0]['options']
        self.assertEqual(row['database_selection']['selected_db_ids'],[options[-1]])
        self.options['question'] = 'different'
        with self.assertRaisesRegex(ValueError,'Changed inputs'):
            self.stage('retrieve')

    def test_corruption_and_missing_catalog(self):
        self.stage('retrieve')
        tokens = self.root/'BIRD/hybridlink/routing/tokens.json'
        tokens.write_text('{}')
        with self.assertRaisesRegex(ValueError,'Changed routing'):
            self.stage('rerank')
        with self.assertRaisesRegex(ValueError,'five candidate'):
            data = self.options['input_dir']/'db_info.json'
            atomic_write_json(data,load_json(data)[:4])
            self.root = self.root/'second'
            self.stage('retrieve')
        self.assertFalse(self.calls)

    def test_length_failure_is_checkpointed_without_generation(self):
        self.stage('retrieve')
        with patch.object(low, 'answer', return_value=dict(status='no_answer',finish='length',output_tokens=2)):
            self.stage('rerank')
        with patch.object(low,'load_engine',side_effect=AssertionError):
            self.stage('rerank')
        self.stage('predict')
        folder = directory('BIRD','hybrid_link',SEEDS[0],root=self.root)
        row, = load_json(folder/'prediction.json')['predictions']
        self.assertEqual(row['status'],'failed')
        self.assertEqual(row['stage_outputs']['database_selection'][0]['reason'],'length')
        self.assertFalse(self.calls)

    def test_incomplete_logits_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'raw logits'):
            low.answer(Item(token_ids=[1,2],logprobs=[None,{}]),{'close':1,'labels':[1,2,3,4,5]})

    def test_ambiguous_answer(self):
        for tokens in ([1],[1,2,1,2],[2,3]):
            result = low.answer(Item(token_ids=tokens,finish_reason='stop'),{'close':1})
            self.assertEqual(result['status'],'no_answer')


class GenerationRoute(unittest.TestCase):
    """Exercise the actual HTTP client with an intercepted, fully offline POST."""

    def test_official_thinking_sampling(self):
        expected = dict(temperature=1., top_p=.95, top_k=20, min_p=0.,
                        presence_penalty=0., repetition_penalty=1.)
        self.assertEqual(low.SAMPLING, expected)
        self.assertEqual(PROFILE['server_selection']['reasoning_effort'], 'low')
        self.assertEqual({k:PROFILE['generation_request'][k] for k in expected}, expected)

    def test_every_generation_turn_uses_openrouter(self):
        from tool import qwen4_runner
        from tool.runtime import Runtime
        from httpx import Client, Response
        answers = {
            'hybrid_link': ['["Orders"]','[]'],
            'single_prompt': ['{"relevant_database":"alpha"}','{"relevant_columns":{"Orders":["Id"]}}'],
            'link': ['alpha']*9,
            'autolink': ['@sql_execution(query="SELECT COUNT(*) FROM alpha.Orders")', '@stop()'],
        }
        for method, replies in answers.items():
            with self.subTest(method=method), ExitStack() as stack:
                root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                inputs = fixture(root/'catalog')
                stack.enter_context(patch.dict(os.environ,OPENROUTER_API_KEY='offline'))
                stack.enter_context(patch.object(api, 'credentials', return_value='offline'))
                stack.enter_context(patch.object(qwen4_runner, 'credentials', return_value='offline'))
                stack.enter_context(patch('tool.dense.enable_cuda'))
                stack.enter_context(patch.object(qwen4_runner,'tokenizer_for',return_value=Tokenizer()))
                if method == 'hybrid_link':
                    stack.enter_context(patch.object(api,'tokenizer_for',return_value=Tokenizer()))
                    stack.enter_context(patch('hybridlink.index.encoder',return_value=vectors))
                    stack.enter_context(patch('hybridlink.engine.encoder',return_value=vectors))
                    stack.enter_context(patch.object(low,'load_engine',side_effect=Scorer))
                    for stage in ('retrieve','rerank'):
                        pipeline.worker(stage,root,'BIRD',method,SEEDS[:1],inputs,1,None)
                embedder = Item(encode=lambda texts, **kw:vectors(texts))
                stack.enter_context(patch.object(Runtime,'embedder',return_value=embedder))
                calls = []
                output = model(iter(replies), calls)

                def post(client, url, *, json):
                    self.assertEqual(url, 'https://openrouter.ai/api/v1/chat/completions')
                    self.assertTrue(client.headers.get('Authorization') == 'Bearer offline', 'Missing test credentials')
                    self.assertEqual(json['provider'], PROFILE['generation_request']['provider'])
                    self.assertEqual(json['model'], PROFILE['generation_request']['model'])
                    self.assertEqual(json['reasoning']['effort'], 'low')
                    self.assertIsInstance(json['seed'], int)
                    self.assertEqual({k:json[k] for k in low.SAMPLING}, low.SAMPLING)
                    return Response(200, json=output(json))

                stack.enter_context(patch.object(Client,'post',post))
                pipeline.worker('predict',root,'BIRD',method,SEEDS[:1],inputs,1,ENDPOINT)
                self.assertEqual(len(calls),len(replies))
                folder = directory('BIRD',method,SEEDS[0],root=root)
                row, = load_json(folder/'prediction.json')['predictions']
                self.assertEqual(row['status'],'success')
