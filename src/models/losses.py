import torch
import torch.nn as nn


class BinaryCrossEntropyLoss(nn.Module):
	"""Binary cross entropy for sigmoid outputs shaped as (batch, 1)."""

	def __init__(self) -> None:
		super().__init__()
		self.criterion = nn.BCELoss()

	def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
		y_true = y_true.float().view(-1, 1)
		y_pred = y_pred.float().view(-1, 1)
		return self.criterion(y_pred, y_true)


def build_loss(name: str = "ce") -> nn.Module:
	"""
	Factory de loss.

	- "ce": binary cross entropy (compatible con salida Sigmoid 1 neurona).
	"""
	name = name.lower()
	if name == "ce":
		return BinaryCrossEntropyLoss()

	raise ValueError(f"Unsupported loss '{name}'. Use: 'ce'.")
