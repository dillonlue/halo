"""Domain-aware projections: one weight matrix and bias per robot domain, stored as embedding rows so a batch mixing
domains gathers each sample's own matrix, and the rows a new domain appends."""

import torch
from torch import nn


@torch.no_grad()
def append_embedding_rows(embedding: nn.Embedding, count: int) -> torch.Tensor:
    """Grow ``embedding`` by ``count`` rows in place, keeping every existing row bit for bit, and return the new rows
    (uninitialized) for the caller to fill."""
    old = embedding.weight
    grown = torch.empty(old.shape[0] + count, old.shape[1], dtype=old.dtype, device=old.device)
    grown[: old.shape[0]] = old
    embedding.weight = nn.Parameter(grown, requires_grad=old.requires_grad)
    embedding.num_embeddings = grown.shape[0]
    return embedding.weight[old.shape[0] :]


class DomainAwareLinear(nn.Module):
    """``y = x @ W[domain] + b[domain]``, with ``W`` held as ``[in_features, out_features]`` per row and computed in
    ``x``'s dtype. A fresh row starts as upstream starts one: ``W`` normal with std ``in_features ** -0.5``, ``b``
    zero."""

    def __init__(self, in_features: int, out_features: int, num_domains: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fc = nn.Embedding(num_domains, in_features * out_features)
        self.bias = nn.Embedding(num_domains, out_features)

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(1)
        batch = domain_id.shape[0]
        weight = self.fc(domain_id).view(batch, self.in_features, self.out_features).to(x.dtype)
        bias = self.bias(domain_id).view(batch, 1, self.out_features).to(x.dtype)
        y = torch.matmul(x, weight) + bias
        return y.squeeze(1) if squeeze else y

    @property
    def init_std(self) -> float:
        return self.in_features**-0.5

    @torch.no_grad()
    def append_domains(self, count: int) -> None:
        append_embedding_rows(self.fc, count).normal_(std=self.init_std)
        append_embedding_rows(self.bias, count).zero_()


class DomainAwareMLP(nn.Module):
    """Two domain-aware linears with an exact GELU between."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int, num_domains: int):
        super().__init__()
        self.fc1 = DomainAwareLinear(in_features, hidden_features, num_domains)
        self.fc2 = DomainAwareLinear(hidden_features, out_features, num_domains)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x, domain_id)), domain_id)

    def append_domains(self, count: int) -> None:
        self.fc1.append_domains(count)
        self.fc2.append_domains(count)
