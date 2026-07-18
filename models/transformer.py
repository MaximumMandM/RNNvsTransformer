from typing import Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        """
        Multi-Head Self-Attention (batch-first).

        Args:
            embed_dim: Total dimension of the model.
            num_heads: Number of parallel attention heads.
        """
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}).")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
     
    @staticmethod
    def _to_4d_mask(mask: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """
        Convert mask to shape (B, 1, T, T) for easy broadcasting.

        Accepts:
        - (T, T)
        - (B, T, T)
        - (B, 1, T, T)
        """
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if mask.dim() != 4:
            raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")
        if mask.size(-1) != seq_len or mask.size(-2) != seq_len:
            raise ValueError(f"Mask last dims must be (T,T) with T={seq_len}, got {tuple(mask.shape)}")
        if mask.size(0) not in (1, batch_size):
            raise ValueError(f"Mask batch dim must be 1 or {batch_size}, got {mask.size(0)}")
        return mask

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, T, D).
            mask: Optional mask. Can be:
                - bool mask where True means "mask out"
                - additive float mask (e.g., 0 / -inf)
                Shapes supported: (T,T), (B,T,T), (B,1,T,T)

        Returns:
            output: (B, T, D)
        """
        B, T, D = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            m = self._to_4d_mask(mask, batch_size=B, seq_len=T).to(device=scores.device)
            if m.dtype == torch.bool:
                scores = scores.masked_fill(m, float("-inf"))
            else:
                scores = scores + m

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.out_proj(out)
        return out


class MLP(nn.Module):
    def __init__(self, embed_dim: int, mlp_dim: int, dropout: float):
        """
        MLP block: Linear -> GELU -> Dropout -> Linear
        """
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int, max_len: int):
        #sinusoidal positional encoding
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float) * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D)
        Returns:
            x + pe[:T]
        """
        T = x.size(1)
        if T <= self.pe.size(0):
            return x + self.pe[:T].unsqueeze(0)
        pe = self.pe.unsqueeze(0).transpose(1, 2)
        pe = F.interpolate(pe, size=T, mode="linear", align_corners=False)
        pe = pe.transpose(1, 2)
        return x + pe


class TransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, dropout: float):
        """
        Pre-LN Transformer Encoder Layer:
        1) Norm -> MHA -> Dropout -> Residual
        2) Norm -> MLP -> Dropout -> Residual
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        h = self.attn(h, mask=mask)
        x = x + self.drop1(h)

        h = self.norm2(x)
        h = self.mlp(h)
        x = x + self.drop2(h)
        return x


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        mlp_dim: int,
        num_heads: int,
        num_layers: int,
        pad_token: int,
        max_len: int,
        dropout: float,
    ):
        """
        Transformer Encoder stack:
        - Token embedding (size vocab_size + 1 to include PAD)
        - Positional encoding
        - Dropout applied AFTER adding positional encodings (required)
        - Stack of encoder layers
        """
        super().__init__()
        self.pad_token = pad_token

        self.token_emb = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=pad_token)
        self.pos_enc = PositionalEncoding(embed_dim=embed_dim, max_len=max_len)

        self.input_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, mlp_dim, dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T)
            lengths: (B,)
            mask: Optional causal/additive mask (T,T) or (B, ...)
        Returns:
            (B, T, D)
        """
        B, T = x.shape
        device = x.device

        pad_mask = (x == self.pad_token)

        combined_mask = None

        if mask is not None:
            if mask.dim() == 2:
                mask_4d = mask.unsqueeze(0).unsqueeze(1)  # (1,1,T,T)
            elif mask.dim() == 3:
                mask_4d = mask.unsqueeze(1)  # (B,1,T,T) or (1,1,T,T)
            elif mask.dim() == 4:
                mask_4d = mask
            else:
                raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")

            combined_mask = mask_4d.to(device=device)

        if pad_mask.any():
            pad_add = torch.zeros((B, 1, T, T), device=device)
            pad_keys = pad_mask[:, None, None, :].expand(B, 1, T, T)
            pad_add = pad_add.masked_fill(pad_keys, float('-inf'))
            combined_mask = pad_add if combined_mask is None else (combined_mask + pad_add)

        h = self.token_emb(x)
        h = self.pos_enc(h)
        h = self.input_dropout(h) 

        for layer in self.layers:
            h = layer(h, mask=combined_mask)

        return h


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        mlp_dim: int,
        num_heads: int,
        num_layers: int,
        num_classes: int,
        pad_token: int,
        max_len: int,
        dropout: float,
    ):
        """
        Transformer Encoder + classification head.
        Uses LAST VALID TOKEN embedding for prediction (required).
        """
        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            mlp_dim=mlp_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            pad_token=pad_token,
            max_len=max_len,
            dropout=dropout,
        )
        self.final_norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """
        Returns:
            logits: (B, num_classes)
        """
        h = self.encoder(x, lengths, mask=mask)
        h = self.final_norm(h)

        B, T, D = h.shape
        idx = (lengths - 1).clamp(min=0)
        batch_idx = torch.arange(B, device=h.device)
        last = h[batch_idx, idx, :]

        logits = self.head(last)

        if return_attention:
            return logits
        return logits
