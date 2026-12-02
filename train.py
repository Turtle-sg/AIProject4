
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import TinyTransformer
from tokenizer import Tokenizer


def load_data():
    with open("data/encoded_data.json", "r", encoding="utf-8") as file:
        token_ids = json.load(file)

    tokenizer = Tokenizer()
    tokenizer.load_vocab("data/vocab.json")

    vocab_size = tokenizer.vocab_size()

    if not token_ids:
        raise ValueError("The encoded dataset is empty.")
    if min(token_ids) < 0 or max(token_ids) >= vocab_size:
        raise ValueError("The encoded dataset contains token IDs outside the vocabulary.")

    print(f"Total tokens: {len(token_ids)}")
    print(f"Vocabulary size: {vocab_size}")

    return token_ids, tokenizer, vocab_size


def make_loaders(
    token_ids,
    sequence_length=128,
    batch_size=16,
    validation_fraction=0.1,
):
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")

    split_index = int(len(token_ids) * (1.0 - validation_fraction))
    train_tokens = token_ids[:split_index]
    val_tokens = token_ids[split_index:]

    def make_dataset(tokens):
        inputs = []
        targets = []
        window_size = sequence_length + 1
        for start in range(0, len(tokens) - window_size + 1, sequence_length):
            window = tokens[start:start + window_size]
            inputs.append(window[:-1])
            targets.append(window[1:])

        if not inputs:
            raise ValueError(
                "Each dataset split must contain at least sequence_length + 1 tokens."
            )

        return TensorDataset(
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
        )

    train_dataset = make_dataset(train_tokens)
    val_dataset = make_dataset(val_tokens)

    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
    )


def train_one_epoch(model, loader, optimizer, criterion, device, vocab_size):
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
        loss.backward()
        optimizer.step()

        token_count = targets.numel()
        total_loss += loss.item() * token_count
        total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("The training loader contains no tokens.")

    return total_loss / total_tokens


def evaluate(model, loader, criterion, device, vocab_size):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))

            token_count = targets.numel()
            total_loss += loss.item() * token_count
            total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("The validation loader contains no tokens.")

    return total_loss / total_tokens


def train_model(token_ids, model_config, epochs=5, batch_size=16,
                learning_rate=0.001, checkpoint_path="best_model.pth",
                expected_vocab_size=None):

    device = torch.device("cpu")
    vocab_size = model_config["vocab_size"]
    sequence_length = model_config["max_seq_len"]
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive.")
    if expected_vocab_size is not None and vocab_size != expected_vocab_size:
        raise ValueError(
            "model_config vocab_size does not match the tokenizer vocabulary size."
        )
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if not token_ids or min(token_ids) < 0 or max(token_ids) >= vocab_size:
        raise ValueError("token_ids must be non-empty and within the model vocabulary.")

    train_loader, val_loader = make_loaders(
        token_ids,
        sequence_length=sequence_length,
        batch_size=batch_size
    )

    model = TinyTransformer(**model_config).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model, train_loader, optimizer,
            criterion, device, vocab_size
        )

        val_loss = evaluate(
            model, val_loader, criterion,
            device, vocab_size
        )

        history.append({
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        # Save the model whenever validation loss improves
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss
            }, checkpoint_path)

    best_model = load_trained_model(checkpoint_path)
    return best_model, history


def load_trained_model(checkpoint_path="best_model.pth"):
    device = torch.device("cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model = TinyTransformer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    return model


def main():
    token_ids, _, vocab_size = load_data()
    model_config = {
        "vocab_size": vocab_size,
        "embedding_dim": 64,
        "num_heads": 2,
        "num_layers": 2,
        "max_seq_len": 128,
        "dropout": 0.1,
    }

    train_model(token_ids, model_config, expected_vocab_size=vocab_size)


if __name__ == "__main__":
    main()
