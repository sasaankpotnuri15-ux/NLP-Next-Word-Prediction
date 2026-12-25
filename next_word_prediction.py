import re
from collections import defaultdict, Counter

class NextWordPredictor:
    def __init__(self, n=2):
        """
        n=2 uses a Bigram model (looks at the last 1 word to predict the next).
        n=3 uses a Trigram model (looks at the last 2 words to predict the next).
        """
        self.n = n
        self.ngrams = defaultdict(Counter)
        self.bigrams = defaultdict(Counter)  # Fallback for unseen trigrams

    def clean_text(self, text):
        text = text.lower()
        # Keep letters, spaces, and apostrophes
        text = re.sub(r"[^a-z\s']", "", text)
        return text.split()

    def train(self, corpus):
        for sentence in corpus:
            tokens = self.clean_text(sentence)
            if len(tokens) < 2:
                continue

            # Build Bigram counts (fallback)
            for i in range(len(tokens) - 1):
                self.bigrams[tokens[i]][tokens[i + 1]] += 1

            # Build N-gram counts
            if self.n > 2 and len(tokens) >= self.n:
                for i in range(len(tokens) - self.n + 1):
                    context = tuple(tokens[i : i + self.n - 1])
                    next_word = tokens[i + self.n - 1]
                    self.ngrams[context][next_word] += 1

    def predict(self, sentence, top_k=3):
        tokens = self.clean_text(sentence)
        if not tokens:
            return []

        # Try N-gram match first
        if self.n > 2 and len(tokens) >= self.n - 1:
            context = tuple(tokens[-(self.n - 1) :])
            if context in self.ngrams:
                return self.ngrams[context].most_common(top_k)

        # Fallback to Bigram (last word)
        last_word = tokens[-1]
        if last_word in self.bigrams:
            return self.bigrams[last_word].most_common(top_k)

        return []


def main():
    # Sample training corpus (you can add more sentences if you like)
    training_sentences = [
        "I am going to college today.",
        "I am going to the library to study.",
        "She is learning machine learning and python.",
        "Machine learning is a part of artificial intelligence.",
        "Artificial intelligence is changing the world.",
        "Today we have a python programming class.",
        "We are building a small project for class.",
        "He is working on a next word prediction model.",
        "Python is easy to learn and very powerful.",
        "Good morning everyone have a great day.",
        "I love to draw and paint in my free time.",
        "Please submit your project before the deadline.",
        "The weather is very nice today.",
        "Data science and machine learning are very popular.",
    ]

    model = NextWordPredictor(n=3)
    model.train(training_sentences)

    print("=" * 55)
    print("   Next Word Prediction for Multiple Sentences")
    print("=" * 55)
    print("Enter one sentence per line.")
    print("Press ENTER on an empty line when you are done.\n")

    user_sentences = []
    while True:
        line = input(f"Sentence {len(user_sentences) + 1}: ").strip()
        if not line:
            break
        user_sentences.append(line)

    # If the user hits Enter immediately, run demo sentences
    if not user_sentences:
        user_sentences = [
            "I am going to",
            "Machine learning is a",
            "Python is easy to",
            "Please submit your project",
            "Good morning everyone",
        ]
        print("\n(No input entered — running sample sentences...)\n")

    print("\n--- Predictions ---")
    for i, sentence in enumerate(user_sentences, start=1):
        predictions = model.predict(sentence, top_k=3)
        if predictions:
            top_word = predictions[0][0]
            all_options = ", ".join([f"'{word}' (count: {cnt})" for word, cnt in predictions])
            print(f"{i}. \"{sentence}\"  -->  Next word: **{top_word}**")
            print(f"   Top suggestions: {all_options}")
        else:
            print(f"{i}. \"{sentence}\"  -->  No prediction found (unseen context).")


if __name__ == "__main__":
    main()