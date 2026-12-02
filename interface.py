from generate import DEFAULT_CHECKPOINT, DEFAULT_VOCAB, generate_text, load_model
from tokenizer import Tokenizer

MAX_NEW_TOKENS = 96
SENTENCES_TO_GENERATE = 2
NO_REPEAT_NGRAM_SIZE = 3


def display_header():
    print("=" * 45)
    print("    SHAKESPEARE TEXT GENERATION PROJECT    ")
    print("=" * 45)
    print()

def get_prompt():
    while True:
        prompt = input("Enter a prompt (or 'exit' to quit): ").strip()

        if prompt.lower() == "exit":
            return None

        if prompt:
            return prompt

        print("Prompt cannot be empty. Please try again.")


def display_generated_text(generated_text):
    print("\nGenerated Text:")
    print("-" * 45)
    print(generated_text)
    print("-" * 45)

def display_menu():
    print("\nWhat would you like to do?")
    print("1. Generate another continuation")
    print("2. Enter a new prompt")
    print("3. Exit")

    return input("Enter your choice (1, 2, or 3): ").strip()


def load_generation_components():
    if not DEFAULT_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {DEFAULT_CHECKPOINT}. Run train.py first."
        )
    if not DEFAULT_VOCAB.is_file():
        raise FileNotFoundError(
            f"Tokenizer vocabulary not found: {DEFAULT_VOCAB}. Run prepare_data.py first."
        )

    tokenizer = Tokenizer()
    tokenizer.load_vocab(DEFAULT_VOCAB)
    if "<UNK>" not in tokenizer.word_to_id:
        raise ValueError(
            f"Vocabulary is missing the required <UNK> token: {DEFAULT_VOCAB}"
        )

    model = load_model(DEFAULT_CHECKPOINT, tokenizer.vocab_size())
    return model, tokenizer


def main():
    display_header()

    try:
        model, tokenizer = load_generation_components()
    except FileNotFoundError as error:
        print(f"Unable to start the text generator: {error}")
        return

    while True:
        prompt = get_prompt()
        if prompt is None:
            print("Exiting the program. Goodbye!")
            return

        while True:
            generated_text = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=MAX_NEW_TOKENS,
                stop_after_sentences=SENTENCES_TO_GENERATE,
                no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            )
            display_generated_text(generated_text)

            choice = display_menu()

            if choice == "1":
                continue

            elif choice == "2":
                break

            elif choice == "3":
                print("Exiting the program. Goodbye!")
                return

            else:
                print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()