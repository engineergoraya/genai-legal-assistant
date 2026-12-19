"""Our own byte-level BPE tokenizer (one tokenizer shared by all three models).

We train the BPE merges ourselves on Phase 1 training text using the
`tokenizers` library (only the BPE algorithm comes from the library; no
pretrained vocabulary). Byte-level means any character can be encoded, so
[UNK] is almost never needed, and decode() restores the exact spacing.

Special tokens (fixed ids): [PAD]=0 [UNK]=1 [CLS]=2 [BOS]=3 [EOS]=4

Train:  python phase1_transformers/tokenizer.py   (writes phase1_transformers/tokenizer/tokenizer.json)
"""
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "phase1"
TOK_PATH = Path(__file__).resolve().parent / "tokenizer" / "tokenizer.json"

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[BOS]", "[EOS]"]
PAD_ID, UNK_ID, CLS_ID, BOS_ID, EOS_ID = range(5)
VOCAB_SIZE = 8000


class LegalTokenizer:
    """Thin wrapper: encode/decode + the special-token ids our models need."""

    def __init__(self, path: Path = TOK_PATH):
        self.tok = Tokenizer.from_file(str(path))
        self.pad_id, self.unk_id, self.cls_id, self.bos_id, self.eos_id = PAD_ID, UNK_ID, CLS_ID, BOS_ID, EOS_ID
        self.vocab_size = self.tok.get_vocab_size()

    def encode(self, text: str, max_len: int | None = None, add_cls: bool = False,
               add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.tok.encode(text).ids
        prefix = ([CLS_ID] if add_cls else []) + ([BOS_ID] if add_bos else [])
        suffix = [EOS_ID] if add_eos else []
        if max_len is not None:  # truncate the text, never the special tokens
            ids = ids[: max_len - len(prefix) - len(suffix)]
        return prefix + ids + suffix

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode([i for i in ids if i >= len(SPECIALS)]).strip()

    def tokens(self, text: str) -> list[str]:
        return self.tok.encode(text).tokens


def training_texts() -> list[str]:
    """Only TRAIN splits, so val/test text never shapes the vocabulary."""
    import pandas as pd
    texts = list(pd.read_csv(DATA / "intent_train.csv").text)
    texts += (DATA / "lm_train.txt").read_text().splitlines()
    for line in (DATA / "simplify_train.jsonl").read_text().splitlines():
        ex = json.loads(line)
        texts += [ex["source"], ex["target"]]
    return texts


def train_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    # lowercase: the Manor & Li data is all lowercase, so we lowercase everything for consistency
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=2, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(training_texts(), trainer=trainer)
    return tok


if __name__ == "__main__":
    tok = train_tokenizer()
    TOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(TOK_PATH))
    t = LegalTokenizer()
    print(f"vocab size = {t.vocab_size}; special ids = {dict(zip(SPECIALS, range(5)))}")
    s = "You may return an unopened item within 14 days for a full refund."
    ids = t.encode(s, add_bos=True, add_eos=True)
    print("text   :", s)
    print("tokens :", t.tokens(s))
    print("ids    :", ids)
    print("decoded:", t.decode(ids))
