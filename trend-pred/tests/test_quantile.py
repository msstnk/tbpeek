"""CPU-small checks of the quantile contract: .venv/bin/python -m unittest discover -s tests (from trend-pred/)."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MEDIAN_IDX, NUM_Q, TAUS, PredictionHead, TrendPredictor, export_onnx


class QuantileTest(unittest.TestCase):
    def test_taus(self):
        self.assertEqual((NUM_Q, TAUS[MEDIAN_IDX]), (9, 0.5))
        self.assertEqual(list(TAUS), sorted(TAUS))

    def test_head_monotone_and_median_is_raw(self):
        torch.manual_seed(0)
        head = PredictionHead(16, 4)
        with torch.no_grad():
            head.proj.weight.mul_(20)  # large random raw outputs
        h = torch.randn(32, 16) * 3
        q = head(h)
        self.assertEqual(tuple(q.shape), (32, 4, NUM_Q))
        self.assertTrue((q[..., 1:] >= q[..., :-1]).all())
        raw = head.proj(head.swiglu(head.norm(h))).view(32, 4, NUM_Q)
        torch.testing.assert_close(q[..., MEDIAN_IDX], raw[..., MEDIAN_IDX])

    def test_head_init_gap(self):
        q = PredictionHead(16, 4)(torch.zeros(1, 16))
        gap = torch.nn.functional.softplus(torch.tensor(-2.2)).item()
        torch.testing.assert_close(q[0, 0, MEDIAN_IDX + 1] - q[0, 0, MEDIAN_IDX], torch.tensor(gap))

    def test_pinball_matches_hand_value(self):
        tau = torch.tensor(TAUS)
        u = torch.tensor(2.0)  # target above every quantile
        pin = torch.maximum(tau * u, (tau - 1) * u)
        torch.testing.assert_close(pin, tau * 2.0)
        u = torch.tensor(-1.0)  # target below
        torch.testing.assert_close(torch.maximum(tau * u, (tau - 1) * u), (1 - tau))

    def test_onnx_matches_torch(self):
        import onnxruntime as ort
        torch.manual_seed(0)
        m = TrendPredictor(max_patches=8, d_model=32, n_heads=4, n_layers=1).eval()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.onnx"
            export_onnx(m, p)
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            self.assertEqual([o.name for o in sess.get_outputs()], ["q"])
            x = torch.randn(2, 8, 32, 2)
            mask = torch.ones(2, 8, dtype=torch.bool)
            last = torch.tensor([7, 7])
            steps = torch.tensor([256.0, 256.0])
            hor = torch.tensor([64.0, 64.0])
            lsr = torch.zeros(2)
            out = sess.run(
                ["q"],
                {
                    "x": x.numpy(), "mask": mask.numpy(), "last_idx": last.numpy(),
                    "in_steps": steps.numpy(), "horizon_steps": hor.numpy(),
                    "log_scale_ratio": lsr.numpy(),
                },
            )[0]
            self.assertEqual(out.shape, (2, 4, NUM_Q))
            ref = m(x, mask, last, steps, hor, lsr).detach().numpy()
            np.testing.assert_allclose(out, ref, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
