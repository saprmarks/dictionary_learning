import torch

from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKTrainer,
)


def test_matryoshka_loss_weighted_sum_and_group_extremes():
    torch.manual_seed(0)
    x = torch.randn(32, 16)
    for group_fractions, group_weights in (
        ([0.0625, 0.0625, 0.125, 0.25, 0.5], None),
        ([0.25, 0.75], [0.3, 0.7]),
    ):
        trainer = MatryoshkaBatchTopKTrainer(
            steps=10,
            activation_dim=16,
            dict_size=64,
            k=4,
            layer=0,
            lm_name="test",
            group_fractions=group_fractions,
            group_weights=group_weights,
            warmup_steps=0,
            device="cpu",
        )
        log = trainer.loss(x, step=0, logging=True)
        f = trainer.ae.encode(x, use_threshold=False)
        x_rec = torch.zeros_like(x) + trainer.ae.b_dec
        per_group = []
        for w_chunk, f_chunk in zip(
            torch.split(trainer.ae.W_dec, trainer.ae.group_sizes.tolist(), dim=0),
            torch.split(f, trainer.ae.group_sizes.tolist(), dim=1),
        ):
            x_rec = x_rec + f_chunk @ w_chunk
            per_group.append((x - x_rec).pow(2).sum(dim=-1).mean().item())
        expected_weighted = sum(g * w for g, w in zip(per_group, trainer.group_weights))
        assert abs(log.losses["l2_loss"] - expected_weighted) < 1e-5
        assert abs(log.losses["min_l2_loss"] - min(per_group)) < 1e-5
        assert abs(log.losses["max_l2_loss"] - max(per_group)) < 1e-5
