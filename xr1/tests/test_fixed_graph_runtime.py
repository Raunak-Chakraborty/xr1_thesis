"""CPU contract tests; deliberately not CUDA/numerical qualification."""
import importlib.util
from pathlib import Path
import threading
import types
import unittest
from unittest.mock import patch

import torch
from PIL import Image

MODULE = Path(__file__).resolve().parents[1] / 'mibot/models/VLA/fixed_graph_runtime.py'
if not MODULE.exists():
    MODULE = Path(__file__).with_name('fixed_graph_runtime.py')
spec = importlib.util.spec_from_file_location('fixed_graph_runtime', MODULE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class FakeProcessor:
    def __init__(self):
        self.template_calls = 0
        self.pixel_calls = 0
        self.bad_reference = False
        self.bad_grid = False
    def image_processor(self, *, images, do_resize, return_tensors):
        assert do_resize is False and return_tensors == 'pt'
        self.pixel_calls += 1
        x = torch.empty((1136,1536))
        x[:576].fill_(images[0].getpixel((0,0))[0])
        x[576:].fill_(images[1].getpixel((0,0))[0])
        grid = [[1,18,32],[1,20,28]] if not self.bad_grid else [[1,20,28],[1,18,32]]
        return {'pixel_values':x, 'image_grid_thw':torch.tensor(grid)}
    def apply_chat_template(self, messages, **kw):
        self.template_calls += 1
        # Simulate a mutating processor to test deep copy before template.
        a,b = messages[1:]
        messages[0] = 'mutated'
        result = self.image_processor(images=[a,b],do_resize=False,return_tensors='pt')
        if self.bad_reference:
            result['pixel_values'][0,0] += 1
        return {'input_ids':torch.zeros((1,362),dtype=torch.long), **result}


def message(a=1,b=2,prompt='test'):
    return [prompt,Image.new('RGB',(1024,576),(a,0,0)),Image.new('RGB',(896,640),(b,0,0))]


class ContractTests(unittest.TestCase):
    def test_camera_order(self):
        m.require_camera_order(m.CAMERA_ORDER)
        with self.assertRaisesRegex(m.GraphContractError,'E_CAMERA_ORDER'):
            m.require_camera_order(m.CAMERA_ORDER[::-1])
    def test_direct_fresh_pixels_and_owned_metadata(self):
        p=FakeProcessor(); d=m.DirectProcessor(p); msg=message()
        a=d(msg); self.assertEqual(msg[0],'test')
        a['input_ids'].fill_(99)
        b=d(message(3,4))
        self.assertEqual(p.template_calls,1)
        self.assertEqual(p.pixel_calls,3)
        self.assertEqual(d.calls,2)
        self.assertEqual(b['input_ids'].sum().item(),0)
        self.assertEqual(b['pixel_values'][0,0].item(),3)
        self.assertEqual(b['pixel_values'][-1,0].item(),4)
        self.assertEqual(a['pixel_values'][0,0].item(),1)
    def test_changed_prompt_rejected_before_image_processing(self):
        p=FakeProcessor(); d=m.DirectProcessor(p); d(message())
        n=p.pixel_calls
        with self.assertRaisesRegex(m.GraphContractError,'E_PROMPT_OR_IMAGE_GEOMETRY_CHANGED'):
            d(message(prompt='different'))
        self.assertEqual(p.pixel_calls,n)
    def test_changed_grid_rejected(self):
        p=FakeProcessor(); d=m.DirectProcessor(p); d(message()); p.bad_grid=True
        with self.assertRaisesRegex(m.GraphContractError,'E_FIXED_GRID_VALUE_CHANGED'):
            d(message())
    def test_first_call_reference_mismatch(self):
        p=FakeProcessor(); p.bad_reference=True; d=m.DirectProcessor(p)
        with self.assertRaisesRegex(m.GraphContractError,'E_PROCESSOR_PARITY_pixel_values'):
            d(message())
        self.assertIsNone(d.key)
    def test_non_cuda_input_rejected(self):
        f,_=m._tensor_graph(lambda x:x,'test')
        with torch.inference_mode(), patch.object(torch,'is_autocast_enabled',return_value=True), patch.object(torch,'get_autocast_dtype',return_value=torch.bfloat16):
            with self.assertRaisesRegex(m.GraphContractError,'E_NONCUDA_GRAPH_INPUT'):
                f(torch.zeros(1))
    @staticmethod
    def stub_engine():
        e=object.__new__(m.FixedGraphEngine);e.model=types.SimpleNamespace(training=False,num_steps=5)
        e._lock=threading.Lock(); e._poisoned=False; e._stream=None; e._patches=[]
        return e
    def test_busy_and_poisoned(self):
        e=self.stub_engine(); e._lock.acquire()
        with self.assertRaisesRegex(m.GraphContractError,'E_CONCURRENT_MODEL_REQUEST'):
            e.run_eager(lambda:None)
        e._lock.release();self.assertFalse(e._poisoned)
        def fail():raise ValueError('injected')
        with self.assertRaisesRegex(ValueError,'injected'): e.run_eager(fail)
        with self.assertRaisesRegex(m.GraphContractError,'E_ENGINE_POISONED'):
            e.run_eager(lambda:None)
    def test_patch_restoration_success_and_failure(self):
        e=self.stub_engine(); o=types.SimpleNamespace(f=lambda:1); orig=o.f
        e._patches=[(o,'f',orig,lambda:2)]
        with patch.object(torch.cuda,'current_stream',return_value='mock_stream'):
            self.assertEqual(e.run(lambda:o.f()),2)
            self.assertIs(o.f,orig)
            def fail():
                self.assertEqual(o.f(),2);raise RuntimeError('test')
            with self.assertRaisesRegex(RuntimeError,'test'):e.run(fail)
            self.assertIs(o.f,orig);self.assertTrue(e._poisoned)

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
