"""The WordPiece tokenizer of BERTimbau (neuralmind/bert-base-portuguese-cased), from the committed tokenizer.json.

The input of the model is the list of words of the text (nlu.shared.words.words); the first word piece of a word decides its label.
`tokenizers` is the engine under the Hugging Face fast tokenizer, so the pieces are the ones that training used.
"""

from dataclasses import dataclass
from functools import cache
from importlib.resources import files

from tokenizers import Tokenizer

MAX_LEN = 64  # word pieces of an input, with [CLS] and [SEP]; the models were trained with this cut


@dataclass(frozen=True)
class Encoded:
    ids: list[int]  # [CLS] pieces... [SEP]
    word_map: list[int | None]  # the index of the word of each piece; None for [CLS] and [SEP]
    truncated: bool  # the text had more than MAX_LEN - 2 pieces; the extra ones were cut

    @property
    def empty(self) -> bool:
        """No word piece at all (an empty text, or only characters that the tokenizer drops)."""
        return len(self.ids) == 2


@cache
def _tokenizer() -> Tokenizer:
    tok = Tokenizer.from_file(str(files("nlu.shared").joinpath("tokenizer.json")))
    tok.no_truncation()
    tok.no_padding()
    return tok


def encode_words(ws: list[str]) -> Encoded:
    tok = _tokenizer()
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    if not ws:
        return Encoded([cls, sep], [None, None], False)
    enc = tok.encode(ws, is_pretokenized=True)  # with [CLS] and [SEP]
    ids, owner = list(enc.ids[1:-1]), list(enc.word_ids[1:-1])
    cut = len(ids) > MAX_LEN - 2
    if cut:
        ids, owner = ids[: MAX_LEN - 2], owner[: MAX_LEN - 2]
    return Encoded([cls, *ids, sep], [None, *owner, None], cut)
