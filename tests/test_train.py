# Synthetic 8x8 images are generated here; the real dataset and weights are not used.
import pytest

torch = pytest.importorskip("torch")

from PIL import Image

from train import SigmaPiLayer, SigmaPiSigmaNet, split_datasets


def test_layer_multiplies_group_sums():
    layer = SigmaPiLayer(input_dim=4, num_factors=2, output_dim=1)
    with torch.no_grad():
        for linear in layer.linears:
            linear.weight.fill_(1.0)
            linear.bias.zero_()
    out = layer(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    assert out.item() == pytest.approx((1 + 2) * (3 + 4))


def test_model_output_shape():
    model = SigmaPiSigmaNet(num_classes=6).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 6)


def test_split_keeps_separate_transforms(tmp_path):
    for name in ("Cone", "Sphere"):
        (tmp_path / name).mkdir()
        for i in range(5):
            Image.new("RGB", (8, 8)).save(tmp_path / name / f"{i}.png")
    train, val = split_datasets(str(tmp_path), lambda _: "train", lambda _: "val")
    assert train[0][0] == "train"
    assert val[0][0] == "val"
    assert len(train) == 8 and len(val) == 2
    assert not set(train.indices) & set(val.indices)
