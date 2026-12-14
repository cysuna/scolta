"""Independent derivatives for the straight-through router and recurrent graph."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from latent_transition.training.adapters import Branch, Experts
from latent_transition.training.objectives import guide_loss

HOSTS = ("monet", "lvr", "ilvr", "ivtlr")


def fixture(host):
    torch.manual_seed(101)

    def linear():
        return nn.Linear(3, 3, bias=False).requires_grad_(False)

    block = SimpleNamespace(
        self_attn=SimpleNamespace(
            q_proj=linear(), k_proj=linear(), v_proj=linear(), o_proj=linear()
        ),
        mlp=SimpleNamespace(down_proj=linear()),
    )
    model = Experts([block], host, 0, rank=2, depth=1)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.25)
    return model, block.self_attn.q_proj


@pytest.mark.parametrize("host", HOSTS)
def test_straight_through_derivative(host):
    # Argmax has no useful finite-difference derivative. Differentiate its
    # softmax surrogate analytically while keeping the forward choice hard.
    m, q = fixture(host)
    x = torch.tensor([[[1.0, -0.2, 0.6]]], requires_grad=True)
    direction = torch.tensor([0.3, 0.8, -0.5])
    with m.slot():
        actual = q(x)
        z, choice, scale, state = m.record
    grad = torch.autograd.grad(
        actual.flatten() @ direction,
        (z, m.router.weight, m.gates.weight, m.gates.bias, x),
    )
    assert not state.requires_grad
    with torch.no_grad():
        v = x.flatten()
        gate_x = v if host != "ivtlr" else v / (v.square().mean() + 1e-6).sqrt()
        p = (m.router.weight @ v).softmax(0)
        i = int(p.argmax())
        assert i == choice.item()
        s = 2 * (m.gates.weight @ gate_x + m.gates.bias).sigmoid()
        maps = torch.stack([2 * b.b.weight @ b.a.weight for b in m.banks["0_q_proj"]])
        values = (maps @ v) @ direction
        assert s[0] != s[1] and values[0] != values[1]
        # d loss / d mix before applying the softmax Jacobian.
        dm = values * s if host == "ivtlr" else values * s[i] + values[i] * s
        dz = p * (dm - p @ dm)
        db = torch.zeros_like(s)
        db[i] = values[i] * s[i] * (1 - s[i] / 2)
        projection = q.weight + s[i] * maps[i]
        dx = projection.T @ direction
        if host != "ivtlr":
            dx += m.router.weight.T @ dz
        torch.testing.assert_close(actual.flatten(), projection @ v)
        torch.testing.assert_close(scale.flatten(), s[i : i + 1])
        for a, b in zip(
            grad,
            (
                dz[None],
                torch.outer(dz, v),
                torch.outer(db, gate_x),
                db,
                dx.reshape_as(x),
            ),
            strict=True,
        ):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("host", HOSTS)
def test_feedback_graph_and_forced_branch(host):
    m, q = fixture(host)
    x = torch.tensor([[[1.0, 2.0, -1.0]]], requires_grad=True)
    h = x
    logits = []
    for _ in range(8):
        with m.slot():
            h = h + 0.2 * q(h)
            logits.append(m.record[0])
    derivatives = torch.autograd.grad(h.square().mean(), [x, *logits])
    assert all(torch.isfinite(d).all() and d.norm() > 0 for d in derivatives)
    with m.slot(1):
        y = q(x)
    y.sum().backward()
    a, b = m.banks["0_q_proj"]
    assert m.router.weight.grad is None
    assert not a.b.weight.grad.count_nonzero() and b.b.weight.grad.norm() > 0
    assert not m.gates.bias.grad[0] and m.gates.bias.grad[1] != 0
    assert q.weight.grad is None
    assert not m.active and m.mix is None and m.scale is None


def test_branch_finite_differences():
    branch = Branch(nn.Linear(3, 2), 2, 0).double()
    with torch.no_grad():
        branch.b.weight.normal_()
    x = torch.randn(2, 3, dtype=torch.double, requires_grad=True)

    def fn(x, a, b):
        return torch.func.functional_call(branch, {"a.weight": a, "b.weight": b}, x)

    assert torch.autograd.gradcheck(fn, (x, branch.a.weight, branch.b.weight))


@pytest.mark.parametrize("balanced", [True, False])
def test_masked_guidance_derivative(balanced):
    z = torch.randn(1, 4, 2, dtype=torch.float64, requires_grad=True)
    rows = [dict(route=[0, 0, 1, -1], secondary=[0, 1, 1, 0])]
    loss = guide_loss(z, rows, balanced)
    weights = (
        z.new_tensor([0.75, 0.375, 1.5, 0]) / 3
        if balanced
        else z.new_tensor([1, 0.5, 1, 0]) / 2.5
    )
    labels = F.one_hot(torch.tensor([0, 0, 1, 0]), 2)
    expected = weights[:, None] * (z.detach().softmax(-1)[0] - labels)
    torch.testing.assert_close(torch.autograd.grad(loss, z)[0][0], expected)


@pytest.mark.parametrize("action", [0, 1])
def test_calibration_derivative_and_margin_cap(action):
    from latent_transition.training.objectives import calibration

    model, _ = fixture("monet")
    x = torch.tensor([[1.0, -0.25, 2.0]])
    rows = [dict(answer="A", choice_count=2)]

    def forward(rows, targets, depth, override):
        assert not torch.is_grad_enabled()
        branch = action if override is None else 1 - action
        # Class A wins by 3 on branch 1 and loses by 1 on branch 0.
        scores = torch.tensor([[[3.0 if branch else -1.0, 0.0]]])
        return scores, None, [(None, torch.tensor([branch]), None, x)] * depth

    host = SimpleNamespace(
        name="monet", experts=model, forward=forward, target=lambda c: [ord(c) - 65]
    )
    loss = calibration(host, rows, [[0]], 3, 2)
    loss.backward()
    diff = (model.router(x)[0, 1] - model.router(x)[0, 0]).detach()
    d = 2 * (diff.sigmoid() - torch.tensor(4.0).sigmoid())
    torch.testing.assert_close(model.router.weight.grad, torch.cat([-d * x, d * x]))
    assert all(p.grad is None for _, p in model.groups()["adapter"])


def test_zero_init_and_first_update():
    m, q = fixture("monet")
    with torch.no_grad():
        for bank in m.banks.values():
            for branch in bank:
                branch.b.weight.zero_()
    x = torch.ones(1, 1, 3)
    baseline = q(x)
    with m.slot():
        output = q(x)
        chosen = int(m.record[1].item())
    assert torch.equal(baseline, output)
    output.sum().backward()
    selected = m.banks["0_q_proj"][chosen]
    assert selected.b.weight.grad.norm() > 0
    for p in (selected.a.weight, m.gates.weight, m.router.weight):
        assert p.grad is not None and p.grad.count_nonzero() == 0
