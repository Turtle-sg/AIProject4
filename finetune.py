
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import TensorDataset, DataLoader
from transformers import Adafactor

# Hugging Face model
MODEL_NAME = "distilbert/distilgpt2"


def load_pretrained_model():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading pretrained model...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    # GPT-2 does not have a separate padding token.
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    return tokenizer, model

def load_training_text():
    with open("data/data.txt", "r", encoding="utf-8") as file:
        text = file.read()

    if not text.strip():
        raise ValueError("Training dataset is empty!")

    print("Dataset loaded successfully!")
    print("Character count:", len(text))

    return text

def tokenize_training_text(text, tokenizer):
    print("\nTokenizing dataset...")

    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    )

    token_ids = encoded["input_ids"].squeeze(0)

    total_tokens = len(token_ids)

    print("Total DistilGPT-2 tokens:", total_tokens)

    # Keep the dataset below the assignment's 100,000-token limit.
    MAX_TOKENS = 99_999

    if total_tokens > MAX_TOKENS:
        token_ids = token_ids[:MAX_TOKENS]
        print("Dataset trimmed to:", len(token_ids), "tokens")

    return token_ids


def create_training_sequences(token_ids, sequence_length=128):
    # Create input sequences and their shifted targets.
    inputs = []
    targets = []

    for i in range(0, len(token_ids) - sequence_length, sequence_length):
        input_sequence = token_ids[i:i + sequence_length]
        target_sequence = token_ids[i + 1:i + sequence_length + 1]

        inputs.append(input_sequence)
        targets.append(target_sequence)

    return torch.stack(inputs), torch.stack(targets)

def create_dataloader(inputs, targets, batch_size=4, shuffle=True):
    dataset = TensorDataset(inputs, targets)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return dataloader

def fine_tune_model(model, dataloader, epochs=1):
    optimizer = Adafactor(
        model.parameters(),
        lr=5e-5,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False
    )

    loss_function = torch.nn.CrossEntropyLoss()

    model.train()

    for epoch in range(epochs):
        total_loss = 0

        print(f"\nEpoch {epoch + 1}/{epochs}")

        for batch_number, (batch_inputs, batch_targets) in enumerate(dataloader):
            optimizer.zero_grad()

            # Get the model's predictions.
            outputs = model(input_ids=batch_inputs)
            logits = outputs.logits

            # Compare predictions with the shifted targets.
            loss = loss_function(
                logits.reshape(-1, logits.size(-1)),
                batch_targets.reshape(-1)
            )

            # Calculate gradients and update model weights.
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            total_loss += loss.item()

            if (batch_number + 1) % 25 == 0:
                print(
                    f"Batch {batch_number + 1} | "
                    f"Loss: {loss.item():.4f}"
                )

        average_loss = total_loss / len(dataloader)

        print(f"Average training loss: {average_loss:.4f}")

    return model

def generate_text(model, tokenizer, prompt):
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.8,
            top_k=50,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return generated_text

def evaluate_model(model, dataloader):
    model.eval()

    total_loss = 0
    total_tokens = 0

    loss_function = torch.nn.CrossEntropyLoss(
        reduction="sum"
    )

    with torch.no_grad():
        for batch_inputs, batch_targets in dataloader:
            outputs = model(input_ids=batch_inputs)

            logits = outputs.logits

            loss = loss_function(
                logits.reshape(-1, logits.size(-1)),
                batch_targets.reshape(-1)
            )

            total_loss += loss.item()
            total_tokens += batch_targets.numel()

    return total_loss / total_tokens


if __name__ == "__main__":
    tokenizer, model = load_pretrained_model()

    print("\nModel loaded successfully!")

    print("Vocabulary size:", tokenizer.vocab_size)
    print("Model parameters:", sum(p.numel() for p in model.parameters()))
    text = load_training_text()

    print("TEST: Reached tokenization section")

    token_ids = tokenize_training_text(text, tokenizer)

    print("Final training token count:", len(token_ids))
    inputs, targets = create_training_sequences(token_ids)

    print("Input shape:", inputs.shape)
    print("Target shape:", targets.shape)

    # Split the data into training and validation sets
    split_index = int(len(inputs) * 0.9)

    train_inputs = inputs[:split_index]
    train_targets = targets[:split_index]

    val_inputs = inputs[split_index:]
    val_targets = targets[split_index:]

    # Create DataLoaders
    train_loader = create_dataloader(
        train_inputs, train_targets, shuffle=True
    )

    val_loader = create_dataloader(
        val_inputs, val_targets, shuffle=False
    )

    print("Training sequences:", len(train_inputs))
    print("Validation sequences:", len(val_inputs))

    model = fine_tune_model(model, train_loader, epochs=1)

    val_loss = evaluate_model(model, val_loader)

    print(f"Validation Loss: {val_loss:.4f}")

    print("\nFine-tuning complete!")

    model.save_pretrained("fine_tuned_model")
    tokenizer.save_pretrained("fine_tuned_model")

    print("Fine-tuned model saved successfully!")

    prompt = "Once upon a time"

    generated = generate_text(model, tokenizer, prompt)

    print("\nFine-tuned model output:")
    print(generated)

    print("First 200 characters:", text[:200])

    # Test the model with a small prompt.
    prompt = "Once upon a time"
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    print("Input token shape:", inputs["input_ids"].shape)
    print("Output shape:", outputs.logits.shape)


