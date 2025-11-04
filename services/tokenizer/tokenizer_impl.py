import json
from typing import List


class UnknownTokenError(Exception):
    def __init__(self, unknown_chars):
        self.unknown_chars = unknown_chars
        super().__init__(f"Unknown tokens: {unknown_chars}")


class Tokenizer:
    """
    Minimal tokenizer ported for the tokenizer microservice.
    """
    def __init__(self):
        symbols = list('0123456789*+-/()=')
        self.vocab = {s: i for i, s in enumerate(symbols)}
        for tok in ('<PAD>', '<SOS>', '<EOS>'):
            self.vocab[tok] = len(self.vocab)
        self.inv_vocab = {i: s for s, i in self.vocab.items()}
        self.special_tokens = ['<EOS>', '<SOS>', '<PAD>']

    def encode(self, text: str) -> List[int]:
        ids = []
        unknown = set()
        i = 0
        L = len(text)
        while i < L:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            matched = False
            for tok in self.special_tokens:
                if text.startswith(tok, i):
                    ids.append(self.vocab[tok])
                    i += len(tok)
                    matched = True
                    break
            if matched:
                continue
            if ch in self.vocab:
                ids.append(self.vocab[ch])
            else:
                unknown.add(ch)
            i += 1

        if unknown:
            raise UnknownTokenError(sorted(list(unknown)))
        return ids

    def decode(self, ids: List[int]) -> str:
        return ''.join(self.inv_vocab[i] for i in ids)

    def save(self, path: str):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str):
        t = cls()
        with open(path, 'r', encoding='utf-8') as f:
            t.vocab = json.load(f)
        t.vocab = {str(k): int(v) for k, v in t.vocab.items()}
        t.inv_vocab = {v: k for k, v in t.vocab.items()}
        t.special_tokens = [k for k in t.vocab.keys() if k.startswith('<') and k.endswith('>')]
        ordered = []
        for s in ('<EOS>', '<SOS>', '<PAD>'):
            if s in t.vocab and s not in ordered:
                ordered.append(s)
        t.special_tokens = ordered + [s for s in t.special_tokens if s not in ordered]
        return t
