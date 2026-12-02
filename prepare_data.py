
from pathlib import Path
import json

from tokenizer import Tokenizer


def main():
    data_path = Path("data/data.txt")

    text = data_path.read_text(encoding="utf-8")

    tokenizer = Tokenizer()
    tokenizer.build_vocab(text)

    encoded_data = tokenizer.encode(text)

    output_path = Path("data/encoded_data.json")
    output_path.write_text(json.dumps(encoded_data), encoding="utf-8")

    vocab_path = Path("data/vocab.json")
    vocab_path.write_text(
        json.dumps(tokenizer.word_to_id, indent=4),
        encoding="utf-8"
    )

    print("Dataset preparation complete!")
    print("Vocabulary size:", tokenizer.vocab_size())
    print("Number of tokens:", len(encoded_data))


if __name__ == "__main__":
    main()
