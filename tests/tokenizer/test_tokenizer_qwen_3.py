import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.tokenizer import tokenizer_qwen_3 as tok_mod  # noqa: E402


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizerBackend:
    SPECIALS = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
    }

    def token_to_id(self, token):
        return self.SPECIALS.get(token)

    def add_special_tokens(self, tokens):
        del tokens
        return 0

    def encode(self, text):
        return FakeEncoding([10 + len(text)])

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        return ",".join(str(i) for i in ids)


def test_tokenizer_encode_respects_special_tokens_and_chat_wrapper(monkeypatch):
    monkeypatch.setattr(tok_mod.Tokenizer, "from_file", lambda _path: FakeTokenizerBackend())
    tok = tok_mod.Qwen_3_Tokenizer(
        tokenizer_file_path="fake.json",
        model_type="instruct",
        apply_chat_template=True,
        add_generation_prompt=False,
    )
    assert tok.encode("<|im_end|>", chat_wrapped=False) == [2]
    wrapped_ids = tok.encode("hello", chat_wrapped=True)
    assert isinstance(wrapped_ids, list)
    assert len(wrapped_ids) > 0


def test_tokenizer_decode_uses_backend(monkeypatch):
    monkeypatch.setattr(tok_mod.Tokenizer, "from_file", lambda _path: FakeTokenizerBackend())
    tok = tok_mod.Qwen_3_Tokenizer(tokenizer_file_path="fake.json", model_type="base")
    assert tok.decode([1, 2, 3]) == "1,2,3"
