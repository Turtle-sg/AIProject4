import re

class Tokenizer:
    def __init__(self):
        self.word_to_id = {
            "<PAD>": 0,
            "<UNK>": 1
        }
        self.id_to_word = {
            0: "<PAD>",
            1: "<UNK>"
        }

    def tokenize(self, text):
        text = text.lower()
        return re.findall(r"\w+|[^\w\s]", text)

    def build_vocab(self, text):
        tokens = self.tokenize(text)

        for token in tokens:
            if token not in self.word_to_id:
                token_id = len(self.word_to_id)
                self.word_to_id[token] = token_id
                self.id_to_word[token_id] = token

    def encode(self, text):
        tokens = self.tokenize(text)
        return [self.word_to_id.get(token, self.word_to_id["<UNK>"]) for token in tokens]

    def decode(self, token_ids):
        tokens = [
            self.id_to_word.get(token_id, "<UNK>")
            for token_id in token_ids
            if token_id != self.word_to_id["<PAD>"]
        ]

        text = " ".join(tokens)

        text = re.sub(r"\s+([.,!?;:])", r"\1", text)

        return text

    def vocab_size(self):
        return len(self.word_to_id)

    def save_vocab(self, file_path):
        import json

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(self.word_to_id, file, indent=4)

    def load_vocab(self, file_path):
        import json

        with open(file_path, "r", encoding="utf-8") as file:
            self.word_to_id = json.load(file)

        self.id_to_word = {
            int(token_id): token
            for token, token_id in self.word_to_id.items()
        }
