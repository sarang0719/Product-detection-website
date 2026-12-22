import json
from pathlib import Path
import tempfile
import unittest

import torch

from demo.vinvl_detector import pack_regions
from hybrid.fusion import FUSION_MODES, HybridCaptioner, HybridFusion
from scripts.evaluate import load_preds, score
from scripts.coco_resume import run_batches
from scripts.local_experiment import score as local_score
from scripts.run_oscar import integrate


class Echo(torch.nn.Module):
    def forward(self, img_feats):
        return img_feats

    def save_pretrained(self, path):
        pass

    @classmethod
    def from_pretrained(cls, path):
        return cls()


class Captioning(unittest.TestCase):
    def test_modes_and_padding(self):
        torch.manual_seed(42)
        feats, cls, patches = torch.randn(3, 4, 10), torch.randn(3, 6), torch.randn(3, 5, 6)
        feats[:, -1] = 0
        for mode in FUSION_MODES:
            with self.subTest(mode=mode):
                model = HybridFusion(8, 2, 6, 8, 2, dropout=0, mode=mode)
                out = model(feats, cls, patches)
                self.assertTrue(torch.equal(out, feats))
                if mode == 'none':
                    continue
                out.sum().backward()
                opt = torch.optim.SGD(model.parameters(), lr=.01)
                opt.step()
                learned = model(feats, cls, patches)
                self.assertTrue(torch.equal(learned[:, -1], feats[:, -1]))
                self.assertTrue(torch.equal(learned[..., -2:], feats[..., -2:]))
                self.assertFalse(torch.equal(learned, feats))
                single = model(feats[:1], cls[:1], patches[:1])
                torch.testing.assert_close(single, learned[:1])
                if mode == 'gate_xattn':
                    self.assertFalse(torch.equal(learned, model(feats, cls, patches * 0)))
                    with self.assertRaises(ValueError):
                        model(feats, cls)
                with tempfile.TemporaryDirectory() as d:
                    HybridCaptioner(Echo(), model).save_pretrained(d)
                    restored = HybridCaptioner.from_pretrained(Echo, d)
                    actual = restored(img_feats=feats, dino_cls=cls, dino_patches=patches)
                    torch.testing.assert_close(learned, actual)

    def test_regions(self):
        x, tags = pack_regions(torch.randn(2, 2048), torch.tensor([[0,0,10,5],[2,4,8,8]]),
                               torch.tensor([.3,.7]), torch.tensor([1,2]),
                               {1:'dog',2:'ball'}, (10, 10))
        self.assertEqual(tags, 'ball dog')
        self.assertEqual(tuple(x.shape), (2, 2054))
        torch.testing.assert_close(x[0, -6:], torch.tensor([.2,.4,.8,.8,.6,.4]))

    def test_reject_incomplete_evaluation(self):
        with self.assertRaises(ValueError):
            score({'1': []}, {})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'pred.json'
            p.write_text(json.dumps([{'image_id':1, 'caption':'caption'}]*2))
            with self.assertRaises(ValueError):
                load_preds(str(p))

    @unittest.skipUnless(Path('Oscar/oscar/run_captioning.py').exists(), 'Oscar absent')
    def test_oscar_entry(self):
        code = integrate(Path('Oscar/oscar/run_captioning.py').read_text())
        compile(code, 'Oscar', 'exec')
        self.assertEqual(code.count('add_dino_inputs('), 3)
        with self.assertRaises(RuntimeError):
            integrate(code)

    def test_evaluation_resumes_after_a_failed_batch(self):
        rows = [{'id': i} for i in range(5)]
        calls = []

        def evaluate(batch):
            calls.append([row['id'] for row in batch])
            if len(calls) == 2:
                raise RuntimeError('Interrupted')
            return len(batch), 2 * len(batch), ['caption'] * len(batch)

        with tempfile.TemporaryDirectory() as d:
            checkpoint = Path(d) / 'resume.json'
            with self.assertRaisesRegex(RuntimeError, 'Interrupted'):
                run_batches(rows, 'first', checkpoint, evaluate, batch_size=2)
            result = run_batches(rows, 'first', checkpoint, evaluate, batch_size=2)
            self.assertEqual(calls, [[0, 1], [2, 3], [2, 3], [4]])
            self.assertEqual(result['correct'], 5)
            self.assertEqual(result['total'], 10)
            self.assertEqual([row['image_id'] for row in result['predictions']], list(range(5)))
            run_batches(rows, 'different', checkpoint, evaluate, batch_size=2)
            self.assertEqual(calls[-3:], [[0, 1], [2, 3], [4]])

    def test_report(self):
        rows = json.loads(Path('results/captions.json').read_text())
        report = json.loads(Path('results/local.json').read_text())
        self.assertEqual(len(rows), report['test'])
        for mode in FUSION_MODES:
            run = report['runs'][mode]
            self.assertEqual(round(100*run['correct']/run['tokens'], 2), run['accuracy'])
            scores = local_score([r['references'] for r in rows], [r[mode] for r in rows])
            for key, value in scores.items():
                self.assertEqual(value, run[key])


if __name__ == '__main__':
    unittest.main()
