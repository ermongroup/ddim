import unittest

import torch

from functions.denoising import ddpm_steps, generalized_steps


class TestDenoising(unittest.TestCase):
    def test_cpu_sampling(self):
        x = torch.ones(2, 1, 4, 4)
        betas = torch.tensor([0.01, 0.02, 0.03])
        for sample in (generalized_steps, ddpm_steps):
            with self.subTest(sampler=sample.__name__):
                steps = []

                def model(xt, t):
                    self.assertEqual(xt.device, x.device)
                    self.assertEqual(t.device, x.device)
                    steps.append(t[0].item())
                    return torch.zeros_like(xt)

                xs, predictions = sample(x, [0, 2], model, betas)
                self.assertEqual(steps, [2, 0])
                self.assertEqual(len(xs), 3)
                self.assertEqual(len(predictions), 2)
                self.assertTrue(torch.allclose(xs[-1], predictions[-1]))
