import json


class UnknownTokenError(Exception):
    def __init__(self, unknown_chars):
        self.unknown_chars = unknown_chars
        super().__init__(f"Unknown tokens: {unknown_chars}")


class Tokenizer:
    """
    Character-level tokenizer where each symbol is a token except whitespace.
    Special tokens like <EOS> are treated as single tokens. Unknown characters
    will raise UnknownTokenError instead of being added automatically.
    """

    def __init__(self):
        # Define a basic alphabet for digits and common operators
        symbols = list('0123456789*+-/()=')
        # We'll keep whitespace out as requested
        self.vocab = {s: i for i, s in enumerate(symbols)}
        # special tokens
        for tok in ('<PAD>', '<SOS>', '<EOS>'):
            self.vocab[tok] = len(self.vocab)
        # inverse map: int -> string
        self.inv_vocab = {i: s for s, i in self.vocab.items()}

        # keep a list of special multi-char tokens to detect when encoding
        self.special_tokens = ['<EOS>', '<SOS>', '<PAD>']

    def encode(self, text):
        """
        Encode text into token ids. Whitespace is ignored. Special tokens
        (like <EOS>) are matched as multi-char tokens. If any character
        (or token) is not in the vocabulary, raises UnknownTokenError with
        a list of unknown characters.
        """
        ids = []
        unknown = set()
        i = 0
        L = len(text)
        while i < L:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            # try to match special tokens first
            matched = False
            for tok in self.special_tokens:
                if text.startswith(tok, i):
                    ids.append(self.vocab[tok])
                    i += len(tok)
                    matched = True
                    break
            if matched:
                continue
            # single-character tokens
            if ch in self.vocab:
                ids.append(self.vocab[ch])
            else:
                unknown.add(ch)
            i += 1

        if unknown:
            raise UnknownTokenError(sorted(list(unknown)))
        return ids

    def decode(self, ids):
        return ''.join(self.inv_vocab[i] for i in ids)

    def add_token(self, token):
        """Add a single token (string of length 1 or a special token like '<EOS>')."""
        if token in self.vocab:
            return self.vocab[token]
        idx = len(self.vocab)
        self.vocab[token] = idx
        self.inv_vocab[idx] = token
        if token.startswith('<') and token.endswith('>') and token not in self.special_tokens:
            self.special_tokens.insert(0, token)
        return idx

    def add_tokens(self, tokens):
        return [self.add_token(t) for t in tokens]

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        t = cls()
        with open(path, 'r', encoding='utf-8') as f:
            t.vocab = json.load(f)
        # ensure keys are strings and values are ints
        t.vocab = {str(k): int(v) for k, v in t.vocab.items()}
        t.inv_vocab = {v: k for k, v in t.vocab.items()}
        # rebuild special_tokens list from any tokens that look like <...>
        t.special_tokens = [k for k in t.vocab.keys() if k.startswith('<') and k.endswith('>')]
        # keep deterministic order (put EOS/SOS/PAD first if present)
        ordered = []
        for s in ('<EOS>', '<SOS>', '<PAD>'):
            if s in t.vocab and s not in ordered:
                ordered.append(s)
        t.special_tokens = ordered + [s for s in t.special_tokens if s not in ordered]
        return t
