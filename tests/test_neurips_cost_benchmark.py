import torch

from scripts.benchmark_neurips_inference_cost import _state_parameter_count


def test_state_parameter_count_counts_only_model_tensors(tmp_path):
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": {
                "a": torch.zeros(2, 3),
                "b": torch.zeros(4),
            },
            "epoch": 1,
        },
        checkpoint,
    )

    assert _state_parameter_count(str(checkpoint)) == 10
