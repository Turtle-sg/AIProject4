"""Generate text with a trained TinyTransformer checkpoint.

The checkpoint may be a TinyTransformer state dict or a dictionary containing
``model_state_dict`` and an optional ``model_config`` dictionary.
"""

import argparse
import math
import re
from pathlib import Path
from typing import Any, Mapping

import torch

from model import TinyTransformer
from tokenizer import Tokenizer


DEFAULT_CHECKPOINT = Path("best_model.pth")
DEFAULT_VOCAB = Path("data/vocab.json")


def _checkpoint_parts(
    checkpoint: Any,
) -> tuple[Mapping[str, torch.Tensor], Mapping[str, Any]]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a model state dictionary")

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        model_config = checkpoint.get("model_config", checkpoint.get("config", {}))
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        model_config = checkpoint.get("model_config", checkpoint.get("config", {}))
    else:
        state_dict = checkpoint
        model_config = {}

    if not isinstance(state_dict, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state_dict.items()
    ):
        raise ValueError("Checkpoint does not contain a valid model state dictionary")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint model_config must be a dictionary")

    return state_dict, model_config


def _model_settings(
    state_dict: Mapping[str, torch.Tensor],
    saved_config: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    token_embedding = state_dict.get("token_embedding.weight")
    position_embedding = state_dict.get("position_encoding.embedding.weight")
    if token_embedding is None or position_embedding is None:
        raise ValueError(
            "Checkpoint is missing TinyTransformer token or position embeddings"
        )

    layer_indices = [
        int(match.group(1))
        for key in state_dict
        if (match := re.match(r"blocks\.(\d+)\.", key))
    ]
    inferred = {
        "embedding_dim": token_embedding.shape[1],
        "num_layers": max(layer_indices) + 1 if layer_indices else 2,
        "max_seq_len": position_embedding.shape[0],
        "num_heads": 2,
        "dropout": 0.1,
    }

    settings = {}
    for name, default in inferred.items():
        settings[name] = overrides.get(
            name, saved_config.get(name, default)
        )
    return settings


def load_model(
    checkpoint_path: Path,
    vocab_size: int,
    *,
    embedding_dim: int | None = None,
    num_heads: int | None = None,
    num_layers: int | None = None,
    max_seq_len: int | None = None,
) -> TinyTransformer:
    """Load a CPU model from a state dict or a training checkpoint."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    state_dict, saved_config = _checkpoint_parts(checkpoint)
    overrides = {
        key: value
        for key, value in {
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "max_seq_len": max_seq_len,
        }.items()
        if value is not None
    }
    settings = _model_settings(state_dict, saved_config, overrides)

    checkpoint_vocab_size = state_dict["token_embedding.weight"].shape[0]
    if checkpoint_vocab_size != vocab_size:
        raise ValueError(
            f"Checkpoint vocabulary size ({checkpoint_vocab_size}) does not match "
            f"the loaded tokenizer ({vocab_size})"
        )

    model = TinyTransformer(vocab_size=vocab_size, **settings)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _blocked_next_tokens(token_ids: list[int], ngram_size: int) -> set[int]:
    if ngram_size == 0 or len(token_ids) < ngram_size:
        return set()

    current_prefix = token_ids[-(ngram_size - 1) :] if ngram_size > 1 else []
    blocked = set()
    for start in range(len(token_ids) - ngram_size + 1):
        ngram = token_ids[start : start + ngram_size]
        if ngram[:-1] == current_prefix:
            blocked.add(ngram[-1])
    return blocked


def generate_text(
    model: TinyTransformer,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 1.0,
    top_k: int = 20,
    stop_after_sentences: int | None = None,
    no_repeat_ngram_size: int = 3,
) -> str:
    """Generate a continuation and return the decoded prompt plus continuation."""
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be zero or greater")
    if stop_after_sentences is not None and stop_after_sentences <= 0:
        raise ValueError("stop_after_sentences must be greater than zero")
    if no_repeat_ngram_size < 0:
        raise ValueError("no_repeat_ngram_size must be zero or greater")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite number greater than zero")
    if top_k < 0:
        raise ValueError("top_k must be zero or greater")

    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("Prompt did not produce any tokens")

    device = next(model.parameters()).device
    sentence_end_ids = {
        token_id
        for token_id in (
            tokenizer.word_to_id.get("."),
            tokenizer.word_to_id.get("!"),
            tokenizer.word_to_id.get("?"),
        )
        if token_id is not None
    }
    completed_sentences = 0

    model.eval()
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = torch.tensor(
                [token_ids[-model.max_seq_len :]],
                dtype=torch.long,
                device=device,
            )
            next_token_logits = model(context)[0, -1] / temperature

            blocked_tokens = _blocked_next_tokens(
                token_ids, no_repeat_ngram_size
            )
            if blocked_tokens:
                filtered_logits = next_token_logits.clone()
                filtered_logits[list(blocked_tokens)] = float("-inf")
                if torch.isfinite(filtered_logits).any():
                    next_token_logits = filtered_logits

            if top_k:
                count = min(top_k, next_token_logits.numel())
                threshold = torch.topk(next_token_logits, count).values[-1]
                next_token_logits = next_token_logits.masked_fill(
                    next_token_logits < threshold, float("-inf")
                )

            probabilities = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1).item()
            token_ids.append(next_token)
            if next_token in sentence_end_ids:
                completed_sentences += 1
                if (
                    stop_after_sentences is not None
                    and completed_sentences >= stop_after_sentences
                ):
                    break

    return tokenizer.decode(token_ids)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate text using a trained TinyTransformer model."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=f"model checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB,
        help=f"tokenizer vocabulary JSON (default: {DEFAULT_VOCAB})",
    )
    parser.add_argument(
        "--prompt",
        help="starting text; if omitted, a prompt is requested interactively",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=40,
        help="maximum number of tokens to generate (default: 40)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="sampling temperature; lower values are less random (default: 1.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="sample only from the top K tokens; use 0 to disable (default: 20)",
    )
    parser.add_argument(
        "--stop-after-sentences",
        type=int,
        help="stop after this many generated sentence endings",
    )
    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=3,
        help="block repeated phrases of this many tokens; use 0 to disable (default: 3)",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        help="override the checkpoint embedding dimension if needed",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        help="override the checkpoint attention head count if needed",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        help="override the checkpoint Transformer layer count if needed",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        help="override the checkpoint maximum sequence length if needed",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {args.checkpoint}. Train the model first "
            "or pass its path with --checkpoint."
        )
    if not args.vocab.is_file():
        raise FileNotFoundError(
            f"Tokenizer vocabulary not found: {args.vocab}. Run prepare_data.py "
            "first or pass its path with --vocab."
        )

    tokenizer = Tokenizer()
    tokenizer.load_vocab(args.vocab)
    if "<UNK>" not in tokenizer.word_to_id:
        raise ValueError(f"Vocabulary is missing the required <UNK> token: {args.vocab}")

    model = load_model(
        args.checkpoint,
        tokenizer.vocab_size(),
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        max_seq_len=args.max_seq_len,
    )
    prompt = args.prompt if args.prompt is not None else input("Enter a prompt: ")
    generated_text = generate_text(
        model,
        tokenizer,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        stop_after_sentences=args.stop_after_sentences,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
    )
    print(generated_text)


if __name__ == "__main__":
    main()