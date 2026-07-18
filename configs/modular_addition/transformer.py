from dataclasses import dataclass, field
from data.modular_addition import VOCAB_SIZE, PAD_TOKEN, MODULUS

@dataclass(frozen=True)
class TransformerModelConfig:
    vocab_size: int = VOCAB_SIZE
    pad_token: int = PAD_TOKEN
    embed_dim: int = 128
    mlp_dim: int = 256
    num_heads: int = 4
    num_layers: int = 2
    num_classes: int = MODULUS
    max_len: int = 64 
    dropout: float = 0.1

@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 256
    max_epochs: int = 10
    k_folds: int = 5
    optimizer: dict = field(default_factory=lambda: {
        "lr": 3e-4,
        "weight_decay": 1e-2
    })

@dataclass(frozen=True)
class Config:
    model: TransformerModelConfig = TransformerModelConfig()
    train: TrainingConfig = TrainingConfig()

config = Config()