import pytest
import torch
import torch.nn.functional as F

from uim_models.export import export_safetensors
from uim_models.losses import cc, ccm, importance_loss, kl, multi_duration_loss, nss
from uim_models.models import Encoder, ImportanceModel, MultiDurationModel


def density(mask, t=3):
    x = torch.rand(len(mask), t, *mask.shape[-2:]) * mask
    return x / x.sum((-2, -1), keepdim=True)


def test_losses_on_known_cases():
    torch.manual_seed(0)
    mask = torch.zeros(2, 1, 16, 16, dtype=torch.bool)
    mask[:, :, 4:12] = True
    p, q = density(mask), density(mask)
    assert cc(p, p, mask) == pytest.approx(torch.ones(2, 3))
    assert kl(p, p, mask) == pytest.approx(torch.zeros(2, 3), abs=1e-5)
    assert (kl(q, p, mask) > 0).all()
    assert ccm(p, p, mask) == pytest.approx(0, abs=1e-6)
    # One fixation on the only nonzero pixel of N valid pixels: NSS = sqrt(N - 1).
    peak = torch.zeros(2, 3, 16, 16)
    peak[..., 5, 5] = 1
    assert nss(peak, peak, mask) == pytest.approx(torch.full((6,), 127**0.5))
    assert len(nss(peak, torch.zeros_like(peak), mask)) == 0
    # Perfect prediction: 3*0 + 10*0 - 5*1 - 1*sqrt(127).
    assert multi_duration_loss(peak, peak, peak, mask) == pytest.approx(-5 - 127**0.5, rel=1e-4)
    logits = 100 * torch.eye(4)[:2]
    perfect = importance_loss(p[:, :1], p[:, :1], mask, logits, torch.tensor([0, 1]))
    assert perfect == pytest.approx(-3, abs=1e-4)


@pytest.mark.parametrize("margin", [1.0, 17.5, 25.0])
def test_class_loss_matches_double_precision(margin):
    mask, category = torch.ones(1, 1, 4, 4, dtype=torch.bool), torch.tensor([0])
    logits = torch.tensor([[0.0, margin, -2.0, -3.0]], requires_grad=True)
    p = density(mask, 1)
    loss = importance_loss(p, p, mask, logits, category)
    exact = logits.detach().double().requires_grad_()
    prob, onehot = exact.softmax(-1), F.one_hot(category, 4)
    definition = -5 * torch.where(onehot > 0, prob.log(), (1 - prob).log()).mean()
    assert loss.item() == pytest.approx(definition.item() - 3, rel=1e-4)
    (gradient,), (expected,) = (
        torch.autograd.grad(loss, logits),
        torch.autograd.grad(definition, exact),
    )
    assert gradient == pytest.approx(expected.float(), rel=1e-4, abs=1e-6)


def test_gradients_of_a_constant_prediction_are_finite():
    torch.manual_seed(0)
    mask = torch.ones(2, 1, 16, 16, dtype=torch.bool)
    target, fixations = density(mask), (torch.rand(2, 3, 16, 16) > 0.9).float()
    constant = torch.full((2, 3, 16, 16), 1 / 256)
    pred = constant.clone().requires_grad_()
    multi_duration_loss(pred, target, fixations, mask).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    pred = constant[:, :1].clone().requires_grad_()
    importance_loss(pred, target[:, :1], mask, torch.zeros(2, 4), torch.tensor([0, 1])).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    # The KL term still moves the prediction toward the target.
    moved = (pred - 1e-4 * pred.grad.sign()).detach()
    assert (kl(moved, target[:, :1], mask) < kl(pred, target[:, :1], mask)).all()


@pytest.mark.parametrize("name", ["dinov2", "resnet50"])
def test_shapes_and_normalization(name):
    torch.manual_seed(0)
    encoder = Encoder(name, pretrained=False)
    mask = torch.zeros(2, 1, 56, 56, dtype=torch.bool)
    mask[:, :, 14:42] = True
    image = torch.rand(2, 3, 56, 56)
    for model, t in ((ImportanceModel(encoder), 1), (MultiDurationModel(encoder), 3)):
        with torch.no_grad():
            pred, logits = model.eval()(image, mask)
        assert pred.shape == (2, t, 56, 56)
        assert pred.sum((-2, -1)) == pytest.approx(torch.ones(2, t))
        assert not pred[:, :, ~mask[0, 0]].any()
        if t == 1:
            assert logits is not None and logits.shape == (2, 4)
    assert not any(p.requires_grad for p in encoder.parameters())


def test_train_blocks():
    encoder = Encoder("dinov2", train_blocks=2, pretrained=False).train()
    blocks = encoder.backbone.blocks
    assert blocks[-1].training and not blocks[0].training
    assert all(p.requires_grad for p in blocks[-2].parameters())
    assert not any(p.requires_grad for p in blocks[-3].parameters())


@pytest.mark.parametrize("kind", [ImportanceModel, MultiDurationModel])
def test_overfits_one_batch(kind):
    torch.manual_seed(0)
    model = kind(Encoder("dinov2", pretrained=False))
    image = torch.rand(2, 3, 56, 56)
    mask = torch.ones(2, 1, 56, 56, dtype=torch.bool)
    y, x = torch.meshgrid(torch.arange(56.0), torch.arange(56.0), indexing="ij")
    target = torch.exp(-((y - 14) ** 2 + (x - 40) ** 2) / 100)
    t = 1 if kind is ImportanceModel else 3
    target = (target / target.sum()).expand(2, t, 56, 56)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    losses = []
    for _ in range(8):
        pred, logits = model(image, mask)
        if logits is None:
            loss = multi_duration_loss(pred, target, (target > target.max() / 2).float(), mask)
        else:
            loss = importance_loss(pred, target, mask, logits, torch.tensor([0, 1]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 1


def test_export_refuses_resnet(tmp_path):
    model = ImportanceModel(Encoder("resnet50", pretrained=False))
    meta = {"license": "MIT", "training_data": "none", "code_commit": "0"}
    with pytest.raises(ValueError, match="research only"):
        export_safetensors(model.state_dict(), tmp_path / "m.safetensors", meta)


@pytest.mark.network
def test_pretrained_dinov2():
    encoder = Encoder("dinov2")
    features = encoder(torch.rand(1, 3, 518, 518))
    assert features.shape == (1, 384, 37, 37)
    assert torch.isfinite(features).all()
