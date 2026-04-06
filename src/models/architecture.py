import torch
import torch.nn as nn


class SpectrumCNN(nn.Module):
	"""1D CNN for spectra with expected sample shape (480, 3)."""

	def __init__(self, dropout: float = 0.4) -> None:
		super().__init__()

		self.features = nn.Sequential(
			nn.Conv1d(in_channels=3, out_channels=32, kernel_size=7, padding=3),
			nn.ReLU(),
			nn.MaxPool1d(kernel_size=2),
			nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
			nn.ReLU(),
			nn.MaxPool1d(kernel_size=2),
			nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
			nn.ReLU(),
			nn.MaxPool1d(kernel_size=2),
			nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
		)

		self.global_avg_pool = nn.AdaptiveAvgPool1d(output_size=1)
		self.classifier = nn.Sequential(
			nn.Linear(256, 64),
			nn.ReLU(),
			nn.Dropout(p=dropout),
			nn.Linear(64, 1),
			nn.Sigmoid(),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""
		Forward pass.

		Accepts either:
		- (batch, 480, 3)
		- (batch, 3, 480)
		"""
		if x.ndim != 3:
			raise ValueError(f"Expected 3D input, got shape {tuple(x.shape)}")

		if x.shape[1] == 480 and x.shape[2] == 3:
			x = x.transpose(1, 2)
		elif x.shape[1] != 3:
			raise ValueError(
				"Expected input shape (batch, 480, 3) or (batch, 3, 480). "
				f"Got {tuple(x.shape)}"
			)

		x = self.features(x)
		x = self.global_avg_pool(x)
		x = x.squeeze(-1)
		x = self.classifier(x)
		return x


def build_model(dropout: float = 0.4) -> SpectrumCNN:
	"""Factory helper to instantiate the CNN architecture."""
	return SpectrumCNN(dropout=dropout)
