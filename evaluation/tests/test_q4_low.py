import unittest
from types import SimpleNamespace

from hybridlink.low import answer


class LowSelectionTests(unittest.TestCase):
    job = dict(close=99, labels=[32, 33, 34, 35, 36])

    def sample(self, ids, scores):
        return SimpleNamespace(token_ids=ids, logprobs=[None]*(len(ids)-1)+[
            {i:SimpleNamespace(logprob=v) for i,v in zip(self.job['labels'],scores)}
        ],finish_reason='stop')

    def test_uses_only_final_answer_scores(self):
        out=self.sample([32,36,99,34],[0,1,9,2,3])
        result=answer(out,self.job)
        self.assertEqual(result,dict(status='success',logits=[0,1,9,2,3],
                                    output_tokens=4,thinking_tokens=2,finish='stop'))

    def test_adaptive_immediate_answer(self):
        result=answer(self.sample([99,35],range(5)),self.job)
        self.assertEqual(result['thinking_tokens'],0)
        self.assertEqual(result['logits'],list(range(5)))

    def test_no_answer_does_not_fall_back_to_thinking(self):
        for ids in ([33],[33,99]):
            self.assertEqual(answer(self.sample(ids,range(5)),self.job)['status'],'no_answer')

    def test_rejects_masked_logits(self):
        with self.assertRaises(ValueError):
            answer(self.sample([99,36],[1,2,3,4,float('-inf')]),self.job)


class LowTimingTests(unittest.TestCase):
    def test_out_of_order_end_times_per_request(self):
        from hybridlink.low import RequestTimer
        first,second=[SimpleNamespace(request_id=i,finished=True,prompt_token_ids=[3,2,1],
                                     outputs=[SimpleNamespace(token_ids=[1,2])]) for i in ('0','1')]
        engine=SimpleNamespace(add_request=lambda key:key+'-internal',
                               step=iter([[second],[first]]).__next__)
        timer=RequestTimer(engine,iter([100,200,500,900]).__next__)
        self.assertEqual(engine.add_request('0'),'0-internal')
        engine.add_request('1')
        engine.step()
        engine.step()
        a,b=timer.receipt(first),timer.receipt(second)
        self.assertEqual((a['elapsed_seconds'],b['elapsed_seconds']),(800e-9,300e-9))
        self.assertEqual((a['input_tokens'],a['total_tokens'],a['llm_calls']),(3,5,1))
        self.assertFalse(timer.started or timer.finished)

    def test_duplicate_completion_rejected(self):
        from hybridlink.low import RequestTimer
        out=SimpleNamespace(request_id='0',finished=True)
        engine=SimpleNamespace(add_request=lambda key:key,step=lambda:[out])
        RequestTimer(engine)
        engine.add_request('0')
        engine.step()
        with self.assertRaises(ValueError):
            engine.step()

    def test_replay_requires_one_finite_measurement_per_real_prompt(self):
        from unittest.mock import patch
        from evaluation import archive as low
        rows=[dict(i=i,ids=[42],seed=i) for i in range(5)]
        valid=[dict(slot=i%4,i=i,request_id=str(i),key=low.digest(r),status='success',
                    finish='stop',logits=[0.0]*5,input_tokens=1,thinking_tokens=3,output_tokens=5,
                    total_tokens=6,llm_calls=1,submitted_ns=100,finished_ns=150,elapsed_seconds=5e-8)
               for i,r in enumerate(rows)]
        with patch.object(low,'check'):
            low.validate_receipts(dict(rows=rows),valid)
            for change in (dict(elapsed_seconds=0),dict(elapsed_seconds=1),dict(input_tokens=2),
                           dict(slot=3),dict(request_id="4"),dict(total_tokens=0),dict(finish="length")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    low.validate_receipts(dict(rows=rows),[dict(valid[0],**change),*valid[1:]])
            with self.assertRaises(ValueError):
                low.validate_receipts(dict(rows=rows),valid[:-1])
