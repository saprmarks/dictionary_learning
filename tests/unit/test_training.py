import pytest
import torch as t

from dictionary_learning.trainers.batch_top_k import BatchTopKTrainer
from dictionary_learning.trainers.matryoshka_batch_top_k import MatryoshkaBatchTopKTrainer
from dictionary_learning.trainers.top_k import TopKTrainer
from dictionary_learning.training import log_stats, trainSAE

ACTIVATION_DIM = 8
DICT_SIZE = 32
CONFIG = dict(
    steps=6,
    activation_dim=ACTIVATION_DIM,
    dict_size=DICT_SIZE,
    k=4,
    layer=0,
    lm_name="test",
    warmup_steps=1,
    seed=0,
)


@pytest.mark.parametrize("normalize_activations", [False, True])
def test_backup_steps(tmp_path, normalize_activations):
    data = iter([t.randn(16, ACTIVATION_DIM) for _ in range(200)])
    # The final SAE overwrites the backups, so keep everything that is saved
    saved = []
    original_save = t.save

    def save(obj, path):
        saved.append(obj)
        original_save(obj, path)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(t, "save", save)
        trainSAE(
            data,
            [dict(trainer=TopKTrainer, device="cpu", **CONFIG)],
            steps=CONFIG["steps"],
            save_dir=str(tmp_path),
            backup_steps=3,
            normalize_activations=normalize_activations,
            device="cpu",
        )

    backups = [obj for obj in saved if "optimizer" in obj]
    assert [backup["step"] for backup in backups] == [0, 3]
    for backup in backups:
        assert (backup["norm_factor"] is not None) == normalize_activations


@pytest.mark.skipif(not t.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "trainer_class, kwargs",
    [
        (TopKTrainer, {}),
        (BatchTopKTrainer, {}),
        (MatryoshkaBatchTopKTrainer, {"group_fractions": [0.5, 0.5]}),
    ],
)
@pytest.mark.parametrize("data_device", ["cpu", "cuda"])
@pytest.mark.parametrize("trainer_device", [None, "cuda"])
def test_top_k_trainers_devices(trainer_class, kwargs, data_device, trainer_device):
    """Train on the GPU with activations from any device, with dead features."""
    trainer = trainer_class(**CONFIG, **kwargs, device=trainer_device)
    ae = trainer.ae
    encoder_bias = ae.b_enc if hasattr(ae, "b_enc") else ae.encoder.bias
    encoder_bias.data[:5] = -100
    trainer.num_tokens_since_fired[:5] = trainer.dead_feature_threshold

    for step in range(3):
        x = t.randn(16, ACTIVATION_DIM, device=data_device)
        log_stats([trainer], step, x, activations_split_by_head=False, transcoder=False)
        trainer.update(step, x)

    assert trainer.dead_features >= 5
    assert {p.device.type for p in ae.parameters()} == {"cuda"}
