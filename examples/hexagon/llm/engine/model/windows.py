"""Non-overlapping token windows for calibration and perplexity."""

from pathlib import Path

import torch

WINDOW = 1024


def tokenize(model_dir, text):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    return torch.tensor(tok.encode(Path(text).read_text(), add_special_tokens=False).ids)


def text_tokens(bos: int | None) -> int:
    """Text tokens per window after reserving a position for an optional BOS."""
    return WINDOW - int(bos is not None)


def token_windows(ids, bos: int | None, limit: int, *, purpose="perplexity"):
    """Yield complete windows in the input format (token list or tensor).
    Scorers predict positions 1..1023. Calibration uses every position."""
    step = text_tokens(bos)
    count = min(limit, len(ids) // step)
    if count < 1:
        raise ValueError(f"{purpose} needs at least one window of {step} text tokens")
    for i in range(count):
        tokens = ids[i * step : (i + 1) * step]
        if bos is not None:
            tokens = torch.cat([torch.tensor([bos]), tokens]) if isinstance(tokens, torch.Tensor) else [bos, *tokens]
        yield tokens


def text_windows(model_dir, text, bos: int | None, limit: int) -> list:
    """The windows that host and device perplexity score: the text file's
    ids, no special tokens added, after the bundle's BOS when it has one."""
    return list(token_windows(tokenize(model_dir, text), bos, limit))
