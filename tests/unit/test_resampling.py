import pytest
import torch as t

from dictionary_learning.trainers.gated_anneal import GatedAnnealTrainer
from dictionary_learning.trainers.p_anneal import PAnnealTrainer
from dictionary_learning.trainers.standard import StandardTrainer

ACTIVATION_DIM = 8
DICT_SIZE = 32


@pytest.mark.parametrize("trainer_class", [StandardTrainer, PAnnealTrainer, GatedAnnealTrainer])
@pytest.mark.parametrize("batch_size", [16, 4])
def test_resample_neurons(trainer_class, batch_size):
    """Dead neurons are resampled from the batch, and living ones aren't changed."""
    n_dead = 6
    n_resampled = min(n_dead, batch_size)
    trainer = trainer_class(
        steps=100,
        activation_dim=ACTIVATION_DIM,
        dict_size=DICT_SIZE,
        layer=0,
        lm_name="test",
        warmup_steps=1,
        sparsity_warmup_steps=1,
        resample_steps=50,
        seed=0,
        device="cpu",
    )
    x = t.randn(batch_size, ACTIVATION_DIM)
    for step in range(3):
        trainer.update(step, x)

    deads = t.zeros(DICT_SIZE, dtype=t.bool)
    deads[10 : 10 + n_dead] = True
    resampled = t.arange(10, 10 + n_resampled)
    kept = t.ones(DICT_SIZE, dtype=t.bool)
    kept[resampled] = False

    ae = trainer.ae
    # Parameters with one row per neuron
    params = {
        name: (lambda p=p, name=name: p.T if name == "decoder.weight" else p)
        for name, p in ae.named_parameters()
        if name not in ("bias", "decoder_bias")
    }
    before = {name: get().detach().clone() for name, get in params.items()}

    trainer.resample_neurons(deads, x)

    # The new directions are distinct inputs of the batch
    directions = x / x.norm(dim=-1, keepdim=True)
    similarity = params["decoder.weight"]()[resampled] @ directions.T
    assert t.allclose(similarity.max(dim=-1).values, t.ones(n_resampled))
    assert len(similarity.argmax(dim=-1).unique()) == n_resampled
    encoder = params["encoder.weight"]()[resampled]
    assert t.allclose(
        t.cosine_similarity(encoder, params["decoder.weight"]()[resampled]), t.ones(n_resampled)
    )

    for name, get in params.items():
        assert t.equal(get()[kept], before[name][kept]), name
        if get().dim() == 1:
            assert (get()[resampled] == 0).all(), name

    for name, p in ae.named_parameters():
        if name in params:
            exp_avg = trainer.optimizer.state[p]["exp_avg"]
            exp_avg = exp_avg.T if name == "decoder.weight" else exp_avg
            assert (exp_avg[resampled] == 0).all(), name
            assert (exp_avg[kept] != 0).any(), name

    # Training continues
    trainer.update(3, x)
    assert all(p.isfinite().all() for p in ae.parameters())
