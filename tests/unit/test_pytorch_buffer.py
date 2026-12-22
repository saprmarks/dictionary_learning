import pytest
import torch as t
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM

from dictionary_learning.pytorch_buffer import collect_activations

SIZES = dict(
    vocab_size=50,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
)


@pytest.fixture(params=["gpt_neox", "llama"])
def layer(request):
    """A model and its second layer. Both call the attention with keyword arguments."""
    t.manual_seed(0)
    if request.param == "gpt_neox":
        model = GPTNeoXForCausalLM(GPTNeoXConfig(**SIZES))
        return model, model.gpt_neox.layers[1], "attention"
    model = LlamaForCausalLM(LlamaConfig(**SIZES))
    return model, model.model.layers[1], "self_attn"


@pytest.mark.parametrize("submodule_name", ["mlp", "attention", "layer"])
def test_collect_activations_input_and_output(layer, submodule_name):
    model, submodule, attention_name = layer
    if submodule_name == "mlp":
        submodule = submodule.mlp
    elif submodule_name == "attention":
        submodule = getattr(submodule, attention_name)

    expected = {}

    def hook(module, args, kwargs, output):
        expected["in"] = args[0] if args else kwargs["hidden_states"]
        expected["out"] = output[0] if isinstance(output, tuple) else output

    inputs = {"input_ids": t.randint(0, 50, (2, 6))}
    handle = submodule.register_forward_hook(hook, with_kwargs=True)
    with t.no_grad():
        model(**inputs)
    handle.remove()

    assert not t.allclose(expected["in"], expected["out"])
    for io in ["in", "out"]:
        activations = collect_activations(model, submodule, inputs, io=io)
        assert t.allclose(activations, expected[io]), io
    # The output is the default
    assert t.allclose(collect_activations(model, submodule, inputs), expected["out"])
    assert not submodule._forward_hooks and not submodule._forward_pre_hooks


def test_collect_activations_invalid_io(layer):
    model, submodule, _ = layer
    with pytest.raises(ValueError, match="io must be"):
        collect_activations(model, submodule, {"input_ids": t.zeros(1, 1).long()}, io="both")
