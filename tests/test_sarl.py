import torch

from crossing2d.sarl import masked_softmax


def test_attention_matches_crowdnav_on_ordinary_scores():
    crowdnav_scores = torch.tensor([[0.0, -0.5, 1.0]], requires_grad=True)
    stable_scores = crowdnav_scores.detach().clone().requires_grad_(True)
    exponentiated = torch.exp(crowdnav_scores) * (crowdnav_scores != 0).float()
    crowdnav = exponentiated / exponentiated.sum(dim=1, keepdim=True)
    stable = masked_softmax(stable_scores)
    weights = torch.tensor([[0.25, 0.75, 1.25]])
    (crowdnav * weights).sum().backward()
    (stable * weights).sum().backward()

    torch.testing.assert_close(stable, crowdnav, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(stable_scores.grad, crowdnav_scores.grad, rtol=2e-5, atol=2e-7)


def test_attention_stays_finite_when_crowdnav_exponentials_underflow():
    scores = torch.tensor([[-166.0, -166.5, -167.0]], requires_grad=True)
    assert torch.exp(scores).sum() == 0
    stable = masked_softmax(scores)
    stable[0, 0].backward()

    assert torch.isfinite(stable).all()
    assert torch.isfinite(scores.grad).all()
    torch.testing.assert_close(stable.sum(dim=1), torch.ones(1))
