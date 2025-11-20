import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    detokenizer = TreebankWordDetokenizer()
    tokens = word_tokenize(example["text"])
    transformed_tokens = []
    immutable_words = {
        # Articles & determiners
        "a", "an", "the", "this", "that", "these", "those", "each", "every",
        # Pronouns
        "i", "me", "we", "us", "you", "he", "him", "she", "her", "it", "they", "them",
        "my", "your", "his", "hers", "its", "our", "their", "who", "whom", "whose",
        # Conjunctions / relatives
        "and", "or", "but", "if", "because", "while", "although", "though", "that", "which",
        # Short prepositions (longer ones can change)
        "in", "on", "at", "by", "of", "to", "for",
        # Auxiliaries 
        "am", "is", "are", "was", "were", "be", "being", "been", "do", "does", "did",
        "have", "has", "had", "can", "could", "should", "would", "will", "shall", "may",
        "might", "must",
        # Common HTML markers / shorthand to avoid corrupting tags
        "br", "bg"
    }

    keyboard_neighbors = {
        "a": "qwsz",   "b": "vghn",    "c": "xdfv",    "d": "ersfcx",
        "e": "wsdfr",  "f": "rtgdcv",  "g": "tyfhvb",  "h": "yugjbn",
        "i": "ujko",   "j": "uikhnm",  "k": "ijolm",   "l": "kop",
        "m": "njk",    "n": "bhjm",    "o": "iklp",    "p": "ol",
        "q": "wa",     "r": "edfgt",   "s": "awedxz",  "t": "rfgyh",
        "u": "yhji",   "v": "cfgb",    "w": "qase",    "x": "zsdc",
        "y": "tghu",   "z": "asx"
    }

    def apply_synonym(word):
        """Return a synonym using the most common WordNet set, or the word itself."""
        word_lower = word.lower()

        if word_lower in immutable_words:
            return word
        synsets = wordnet.synsets(word_lower)

        if not synsets:
            return word  

        best_synset = synsets[0]  # Most common 
        synonyms = [lemma.name() for lemma in best_synset.lemmas()]
        synonyms = [s for s in synonyms if s.lower() != word_lower]

        if not synonyms:
            return word

        chosen = random.choice(synonyms).replace("_", " ")

        if word[0].isupper():
            return chosen.capitalize()
        return chosen.lower()

    def apply_typo(word):
        """QWERTY neighbor swap or character deletion."""
        if not word:
            return word

        typo_mode = random.random()

        if typo_mode < 0.25 and len(word) > 1:
            drop_idx = random.randrange(len(word))
            return word[:drop_idx] + word[drop_idx + 1:]

        idx = random.randrange(len(word))
        char = word[idx]
        neighbors = keyboard_neighbors.get(char.lower())

        if not neighbors:
            return word

        replacement = random.choice(neighbors)
        if char.isupper():
            replacement = replacement.upper()

        return word[:idx] + replacement + word[idx + 1:]

    i = 0
    while i < len(tokens):
        token = tokens[i]
        new_token = token  # default: keep token
        attach_next = False

        if token.isalpha() and token[0].islower():
            r = random.random()

            if r <= 0.15:
                new_token = apply_typo(token)

            if r >= 0.65:
                new_token = apply_synonym(token)

            if (
                i + 1 < len(tokens)
                and tokens[i + 1].isalpha()
                and tokens[i + 1][0].islower()
                and random.random() < 0.10
            ):
                # Remove the space after this corrupted token
                new_token = new_token + tokens[i + 1]
                attach_next = True
        
        transformed_tokens.append(new_token)

        i += 2 if attach_next else 1

    example["text"] = detokenizer.detokenize(transformed_tokens)

    ##### YOUR CODE ENDS HERE ######

    return example
