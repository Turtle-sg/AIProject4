"""A small, decoder-only Transformer for next-token language modeling."""

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Learned positional embeddings for sequences up to ``max_seq_len``."""

    def __init__(self, max_seq_len: int, embedding_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, embedding_dim)

    def forward(self, sequence_length: int) -> torch.Tensor:
        positions = torch.arange(
            sequence_length, device=self.embedding.weight.device
        )
        return self.embedding(positions)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention that cannot attend to future tokens."""

    def __init__(
        self, embedding_dim: int, num_heads: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query_key_value = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, embedding_dim = inputs.shape
        query_key_value = self.query_key_value(inputs)
        query, key, value = query_key_value.chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch_size, sequence_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        query = split_heads(query)
        key = split_heads(key)
        value = split_heads(value)

        attention_scores = (query @ key.transpose(-2, -1)) / (self.head_dim**0.5)
        causal_mask = torch.ones(
            sequence_length,
            sequence_length,
            device=inputs.device,
            dtype=torch.bool,
        ).tril()
        attention_scores = attention_scores.masked_fill(
            ~causal_mask, torch.finfo(attention_scores.dtype).min
        )
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)

        attended = attention_weights @ value
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, embedding_dim
        )
        return self.output_dropout(self.output_projection(attended))


class TransformerBlock(nn.Module):
    """Pre-normalized Transformer block with attention and an MLP."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.attention = CausalSelfAttention(embedding_dim, num_heads, dropout)
        self.mlp_norm = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs + self.attention(self.attention_norm(inputs))
        return inputs + self.mlp(self.mlp_norm(inputs))


class TinyTransformer(nn.Module):
    """Decoder-only Transformer that returns next-token logits.

    Args:
        vocab_size: Number of tokens in the tokenizer vocabulary.
        embedding_dim: Token and hidden-state width.
        num_heads: Number of causal self-attention heads.
        num_layers: Number of Transformer blocks.
        max_seq_len: Maximum supported input sequence length.
        dropout: Dropout probability used in attention and MLP layers.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        max_seq_len: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_encoding = PositionalEncoding(max_seq_len, embedding_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(embedding_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(batch_size, sequence_length, vocab_size)``."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch_size, sequence_length)")
        if input_ids.size(1) == 0:
            raise ValueError("input_ids must contain at least one token")
        if input_ids.size(1) > self.max_seq_len:
            raise ValueError(
                f"sequence length {input_ids.size(1)} exceeds "
                f"max_seq_len {self.max_seq_len}"
            )

        hidden_states = self.token_embedding(input_ids)
        hidden_states = hidden_states + self.position_encoding(input_ids.size(1))
        hidden_states = self.embedding_dropout(hidden_states)
        hidden_states = self.blocks(hidden_states)
        return self.output_projection(self.final_norm(hidden_states))