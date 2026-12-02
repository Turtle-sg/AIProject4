def display_header():
    print("=" * 45)
    print("    SHAKESPEARE TEXT GENERATION PROJECT    ")
    print("=" * 45)
    print()

def get_prompt():
    while True:
        prompt = input("Enter a prompt (or 'exit' to quit): ").strip()

        if prompt:
            return prompt

        print("Prompt cannot be empty. Please try again.")


def get_generation_length():
    while True:
        try:
            length = int(input("Enter the number of tokens to generate: "))

            if length > 0:
                return length
            
            print("Length must be a positive integer. Please try again.")

        except ValueError:
            print("Invalid input. Please enter a positive integer.")

def display_generated_text(generated_text):
    print("\nGenerated Text:")
    print("-" * 45)
    print(generated_text)
    print("-" * 45)

def display_menu():
    print("\nWhat would you like to do?")
    print("1. Generate more text")
    print("2. Enter a new prompt")
    print("3. Exit")

    return input("Enter your choice (1, 2, or 3): ").strip()

def main():
    display_header()

    while True:
        prompt = get_prompt()
        generation_length = get_generation_length()

        generated_text = (
            f"[Generated text based on the prompt '{prompt}' with length {generation_length}]"
        )

        display_generated_text(generated_text)

        while True:
            choice = display_menu()

            if choice == "1":
                generated_text = (
                    f"[Generated text based on the prompt '{prompt}' with length {generation_length}]"
                )
                display_generated_text(generated_text)

            elif choice == "2":
                break 

            elif choice == "3":
                print("Exiting the program. Goodbye!")
                return

            else:
                print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()