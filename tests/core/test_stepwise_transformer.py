import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import StepWiseTransformer

T = 48
SCHEMA = {
    "measurements": "tensor",
    "observed": "tensor",
    "padding_mask": "tensor",
    "static": "tensor",
}


def make_samples(n=4, v=36, steps=20, density=0.3, seed=0):
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        observed = (rng.random((T, v)) < density).astype(np.float32)
        observed[steps:] = 0.0
        measurements = (observed * rng.standard_normal((T, v))).astype(np.float32)
        padding_mask = np.zeros(T, dtype=np.float32)
        padding_mask[:steps] = 1.0
        samples.append(
            {
                "patient_id": f"p{i}",
                "measurements": measurements,
                "observed": observed,
                "padding_mask": padding_mask,
                "static": rng.standard_normal(8).astype(np.float32),
                "mortality": i % 2,
            }
        )
    return samples


def build(samples):
    dataset = create_sample_dataset(
        samples=samples,
        input_schema=SCHEMA,
        output_schema={"mortality": "binary"},
    )
    batch = next(iter(get_dataloader(dataset, batch_size=len(samples))))
    return dataset, batch


class TestStepWiseTransformer(unittest.TestCase):
    def setUp(self):
        self.dataset, self.batch = build(make_samples())

    def test_all_embedding_types(self):
        for kind in ("raw", "direct", "grouped"):
            with self.subTest(kind=kind):
                torch.manual_seed(0)
                model = StepWiseTransformer(self.dataset, embedding_type=kind)
                out = model(**self.batch)
                self.assertEqual(out["logit"].shape[0], 4)
                self.assertEqual(out["y_prob"].shape, out["logit"].shape)
                self.assertTrue(torch.isfinite(out["loss"]))
                out["loss"].backward()
                grads = [p.grad for p in model.parameters() if p.requires_grad]
                self.assertTrue(
                    any(g is not None and g.abs().sum() > 0 for g in grads)
                )

    def test_invalid_embedding_type(self):
        with self.assertRaises(ValueError):
            StepWiseTransformer(self.dataset, embedding_type="bad")

    def test_groups_must_cover_all_variables(self):
        with self.assertRaises(ValueError):
            StepWiseTransformer(
                self.dataset, embedding_type="grouped", groups={"only": ("HR",)}
            )

    def test_single_variable_group(self):
        names = ("a", "b", "c", "d")
        dataset, batch = build(make_samples(v=4))
        model = StepWiseTransformer(
            dataset,
            embedding_type="grouped",
            variables=names,
            groups={"g1": ("a",), "g2": ("b", "c", "d")},
        )
        out = model(**batch)
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_hours_without_observations(self):
        dataset, batch = build(make_samples(density=0.0))
        for kind in ("raw", "direct", "grouped"):
            with self.subTest(kind=kind):
                model = StepWiseTransformer(dataset, embedding_type=kind)
                out = model(**batch)
                self.assertTrue(torch.isfinite(out["logit"]).all())
                self.assertTrue(torch.isfinite(out["loss"]))

    def test_no_label_gives_no_loss(self):
        batch = {k: v for k, v in self.batch.items() if k != "mortality"}
        model = StepWiseTransformer(self.dataset, embedding_type="grouped")
        out = model(**batch)
        self.assertNotIn("loss", out)
        self.assertIn("y_prob", out)

    def test_probabilities_in_range(self):
        model = StepWiseTransformer(self.dataset, embedding_type="direct")
        model.eval()
        with torch.no_grad():
            prob = model(**self.batch)["y_prob"]
        self.assertTrue(((prob >= 0) & (prob <= 1)).all())

    def test_eval_is_deterministic(self):
        model = StepWiseTransformer(self.dataset, embedding_type="grouped")
        model.eval()
        with torch.no_grad():
            first = model(**self.batch)["logit"]
            second = model(**self.batch)["logit"]
        self.assertTrue(torch.allclose(first, second))


if __name__ == "__main__":
    unittest.main()
