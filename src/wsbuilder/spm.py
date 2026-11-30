"""SentencePiece tokenizer of GGUF files (``tokenizer.ggml.model == "llama"``), stdlib only.

Llama 2, Mistral, Gemma and Phi-3 GGUF files carry a SentencePiece vocabulary:
one string, score and type per token. :class:`SentencePieceTokenizer`
encodes like llama.cpp's ``llm_tokenizer_spm``:

* text is split around special tokens (types control, user defined and
  unknown, leftmost-longest match); each piece of plain text gets a leading
  space when ``add_space_prefix`` is set, spaces become ``"▁"`` (U+2581) and
  the piece is cut into UTF-8 characters;
* neighbouring symbols merge while their concatenation is a token, always the
  pair with the highest score first (ties: the leftmost pair);
* a symbol that is not a token becomes its UTF-8 bytes as ``<0xXX>`` tokens.

Decoding turns ``"▁"`` back into spaces and byte tokens into their bytes; it
does not drop the leading space (llama.cpp's streaming output keeps it too).
Unused tokens (type 5) decode to nothing.

The tokenizer is saved as a small JSON document (:meth:`to_json`), the file
a graph model names with ``{"type": "sentencepiece", "file": ...}``.
"""

import codecs
import heapq
import json
import re
from collections.abc import Mapping
from pathlib import Path

__all__ = ["SPM_FORMAT", "SentencePieceStreamDecoder", "SentencePieceTokenizer"]

SPM_FORMAT = "wsbuilder-sentencepiece"
_SPACE = "▁"
_BYTE_TOKEN = re.compile(r"<0x([0-9A-Fa-f]{2})>")
#: GGUF token types.
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
_SPECIAL_TYPES = (UNKNOWN, CONTROL, USER_DEFINED)


def _matcher(contents):
    if not contents:
        return None
    # Longest alternatives first: at the leftmost position, the longest wins.
    return re.compile("|".join(map(re.escape, sorted(contents, key=len, reverse=True))))


def _int_list(values, name, count):
    if (not isinstance(values, (list, tuple)) or len(values) != count
            or not all(type(value) is int for value in values)):
        raise ValueError(f"{name} must be a list of ints, one per token")
    return list(values)


class SentencePieceTokenizer:
    """SentencePiece (SPM) tokenizer with llama.cpp's merge order (module docstring).

    ``tokens``, ``scores`` and ``types`` give one entry per token id (types
    as in GGUF: 1 normal, 2 unknown, 3 control, 4 user defined, 5 unused,
    6 byte). The interface matches :class:`~wsbuilder.bpe.BPETokenizer` where
    the graph engine needs it.
    """

    def __init__(self, tokens, scores=None, types=None, *, add_space_prefix=True,
                 bos_token_id=None, eos_token_id=None, unk_token_id=None, pad_token_id=None,
                 add_bos_token=False, add_eos_token=False):
        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise ValueError("tokens must be a non-empty list of strings")
        count = len(tokens)
        scores = [0.0] * count if scores is None else scores
        if (not isinstance(scores, (list, tuple)) or len(scores) != count
                or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                           for value in scores)):
            raise ValueError("scores must be a list of numbers, one per token")
        types = [NORMAL] * count if types is None else _int_list(types, "types", count)
        self._tokens = []
        self._vocab = {}
        self._scores = [float(value) for value in scores]
        self._types = types
        self._bytes = {}
        specials = []
        for token_id, token in enumerate(tokens):
            if not isinstance(token, str):
                raise ValueError("tokens must be strings")
            self._tokens.append(token)
            token_type = types[token_id]
            # llama.cpp's text_to_token keeps the first id of a repeated text.
            self._vocab.setdefault(token, token_id)
            if token_type == BYTE:
                match = _BYTE_TOKEN.fullmatch(token)
                if match is None:
                    raise ValueError(f"byte token {token!r} is not written <0xXX>")
                self._bytes[token_id] = int(match.group(1), 16)
            elif token_type in _SPECIAL_TYPES and token:
                specials.append((token, token_type))
        self._byte_ids = {}
        for byte in range(256):
            token_id = self._vocab.get(f"<0x{byte:02X}>")
            if token_id is None:
                token_id = self._vocab.get(chr(byte)) if byte < 128 else None
            self._byte_ids[byte] = token_id
        self._special = {token: self._vocab[token] for token, _ in specials}
        # Like llama.cpp, user-defined tokens are split out even without parse_special.
        self._matchers = {
            True: _matcher([token for token, _ in specials]),
            False: _matcher([token for token, kind in specials if kind == USER_DEFINED]),
        }
        self.add_space_prefix = bool(add_space_prefix)
        self.bos_token_id = self._check_id(bos_token_id, "bos_token_id")
        self.eos_token_id = self._check_id(eos_token_id, "eos_token_id")
        self.unk_token_id = self._check_id(unk_token_id, "unk_token_id")
        self.pad_token_id = self._check_id(pad_token_id, "pad_token_id")
        self.add_bos_token = bool(add_bos_token)
        self.add_eos_token = bool(add_eos_token)
        if self.add_bos_token and self.bos_token_id is None:
            raise ValueError("add_bos_token requires bos_token_id")
        if self.add_eos_token and self.eos_token_id is None:
            raise ValueError("add_eos_token requires eos_token_id")

    # -- construction -----------------------------------------------------

    @classmethod
    def from_gguf_metadata(cls, metadata, **options):
        """Build from GGUF metadata (``tokenizer.ggml.*``, model ``"llama"``)."""
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        model = metadata.get("tokenizer.ggml.model")
        if model != "llama":
            raise ValueError(f"not a SentencePiece GGUF tokenizer (model {model!r})")
        tokens = metadata.get("tokenizer.ggml.tokens")
        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise ValueError("GGUF metadata needs a non-empty tokenizer.ggml.tokens list")
        for key, name in (("bos_token_id", "bos"), ("eos_token_id", "eos"),
                          ("unk_token_id", "unknown"), ("pad_token_id", "padding")):
            value = metadata.get(f"tokenizer.ggml.{name}_token_id")
            if value is not None and not 0 <= value < len(tokens):
                value = None  # some files point padding past the vocabulary
            options.setdefault(key, value)
        # llama.cpp's defaults for SPM vocabularies: BOS on, EOS off, space prefix on.
        options.setdefault("add_bos_token",
                           bool(metadata.get("tokenizer.ggml.add_bos_token", True))
                           and options.get("bos_token_id") is not None)
        options.setdefault("add_eos_token",
                           bool(metadata.get("tokenizer.ggml.add_eos_token", False))
                           and options.get("eos_token_id") is not None)
        options.setdefault("add_space_prefix",
                           bool(metadata.get("tokenizer.ggml.add_space_prefix", True)))
        return cls(list(tokens), metadata.get("tokenizer.ggml.scores"),
                   metadata.get("tokenizer.ggml.token_type"), **options)

    @classmethod
    def from_json(cls, data):
        """Build from the document of :meth:`to_json` (dict, JSON text or bytes)."""
        if isinstance(data, (bytes, bytearray)):
            data = bytes(data).decode("utf-8")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError as error:
                raise ValueError(f"invalid tokenizer JSON: {error}") from None
        if not isinstance(data, Mapping) or data.get("format") != SPM_FORMAT:
            raise ValueError(f"not a {SPM_FORMAT} tokenizer file")
        options = {key: data.get(key) for key in (
            "bos_token_id", "eos_token_id", "unk_token_id", "pad_token_id")}
        for key in ("add_space_prefix", "add_bos_token", "add_eos_token"):
            value = data.get(key, key == "add_space_prefix")
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            options[key] = value
        return cls(data.get("tokens"), data.get("scores"), data.get("types"), **options)

    @classmethod
    def from_file(cls, path):
        return cls.from_json(Path(path).read_bytes())

    def to_json(self):
        """A JSON-serializable document that :meth:`from_json` reads back."""
        return {
            "format": SPM_FORMAT,
            "version": 1,
            "add_space_prefix": self.add_space_prefix,
            "add_bos_token": self.add_bos_token,
            "add_eos_token": self.add_eos_token,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "unk_token_id": self.unk_token_id,
            "pad_token_id": self.pad_token_id,
            "tokens": list(self._tokens),
            "scores": list(self._scores),
            "types": list(self._types),
        }

    # -- vocabulary -------------------------------------------------------

    def _check_id(self, token_id, name):
        if token_id is None:
            return None
        if type(token_id) is not int or not 0 <= token_id < len(self._tokens):
            raise ValueError(f"{name} {token_id!r} is not a token id")
        return token_id

    @property
    def vocab_size(self):
        return len(self._tokens)

    @property
    def special_tokens(self):
        """Control, user-defined and unknown tokens, as ``{content: id}``."""
        return dict(self._special)

    added_tokens = special_tokens

    def token_to_id(self, token):
        return self._vocab.get(token)

    def id_to_token(self, token_id):
        if type(token_id) is not int or not 0 <= token_id < len(self._tokens):
            return None
        return self._tokens[token_id]

    # -- encoding ---------------------------------------------------------

    def _tokenize(self, text, ids):
        """llama.cpp ``llm_tokenizer_spm_session::tokenize`` on escaped text."""
        symbols = list(text)
        count = len(symbols)
        if not count:
            return
        following = list(range(1, count)) + [-1]
        previous = list(range(-1, count - 1))
        vocab, scores = self._vocab, self._scores
        heap = []

        def add_bigram(left, right):
            if left < 0 or right < 0:
                return
            merged = symbols[left] + symbols[right]
            token_id = vocab.get(merged)
            if token_id is not None:
                # Highest score first, then the leftmost pair.
                heapq.heappush(heap, (-scores[token_id], left, right, len(merged)))

        for index in range(1, count):
            add_bigram(index - 1, index)
        while heap:
            _, left, right, size = heapq.heappop(heap)
            first, second = symbols[left], symbols[right]
            if not first or not second or len(first) + len(second) != size:
                continue
            symbols[left] = first + second
            symbols[right] = ""
            after = following[right]
            following[left] = after
            if after >= 0:
                previous[after] = left
            add_bigram(previous[left], left)
            add_bigram(left, after)
        index = 0
        while index != -1:
            symbol = symbols[index]
            token_id = vocab.get(symbol)
            if token_id is not None:
                ids.append(token_id)
            else:
                for byte in symbol.encode("utf-8"):
                    byte_id = self._byte_ids[byte]
                    if byte_id is None:
                        if self.unk_token_id is None:
                            raise ValueError(f"no token for the byte 0x{byte:02X}")
                        byte_id = self.unk_token_id
                    ids.append(byte_id)
            index = following[index]

    def encode(self, text, *, add_special_tokens=False, allow_special=True,
               split_added_tokens=True):
        """Token ids of ``text``.

        Special tokens written in the text become their ids; with
        ``allow_special=False`` only user-defined ones do (like llama.cpp
        without ``parse_special``) and with ``split_added_tokens=False`` none.
        ``add_special_tokens=True`` adds BOS/EOS when ``add_bos_token``/
        ``add_eos_token`` are set.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        pieces = []
        matcher = self._matchers[bool(allow_special)] if split_added_tokens else None
        if matcher is not None:
            position = 0
            for match in matcher.finditer(text):
                if match.start() > position:
                    pieces.append(text[position:match.start()])
                pieces.append(self._special[match.group()])
                position = match.end()
            if position < len(text):
                pieces.append(text[position:])
        elif text:
            pieces.append(text)
        ids = [self.bos_token_id] if add_special_tokens and self.add_bos_token else []
        previous_special = True
        for piece in pieces:
            if type(piece) is int:
                ids.append(piece)
                previous_special = True
                continue
            if self.add_space_prefix and previous_special:
                piece = " " + piece
            self._tokenize(piece.replace(" ", _SPACE), ids)
            previous_special = False
        if add_special_tokens and self.add_eos_token:
            ids.append(self.eos_token_id)
        return ids

    # -- decoding ---------------------------------------------------------

    def _token_bytes(self, token_id, skip_special_tokens):
        if type(token_id) is not int:
            raise ValueError("token ids must be integers")
        if not 0 <= token_id < len(self._tokens):
            raise ValueError(f"token id {token_id} is out of range")
        token_type = self._types[token_id]
        if token_type == BYTE:
            return bytes((self._bytes[token_id],))
        if token_type == UNUSED:
            return b""
        if token_type in (CONTROL, UNKNOWN) and skip_special_tokens:
            return b""
        token = self._tokens[token_id]
        if token_type == NORMAL:
            token = token.replace(_SPACE, " ")
        return token.encode("utf-8", "surrogateescape")

    def decode(self, ids, *, skip_special_tokens=False):
        """Text of ``ids``; invalid UTF-8 becomes U+FFFD."""
        data = bytearray()
        for token_id in ids:
            data += self._token_bytes(token_id, skip_special_tokens)
        return data.decode("utf-8", errors="replace")

    def stream_decoder(self, *, skip_special_tokens=False):
        return SentencePieceStreamDecoder(self, skip_special_tokens=skip_special_tokens)


class SentencePieceStreamDecoder:
    """Decodes ids one at a time, holding back incomplete UTF-8 sequences."""

    def __init__(self, tokenizer, *, skip_special_tokens=False):
        self.tokenizer = tokenizer
        self.skip_special_tokens = bool(skip_special_tokens)
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id):
        return self._decoder.decode(self.tokenizer._token_bytes(token_id,
                                                                self.skip_special_tokens))

    def flush(self):
        text = self._decoder.decode(b"", final=True)
        self._decoder.reset()
        return text
