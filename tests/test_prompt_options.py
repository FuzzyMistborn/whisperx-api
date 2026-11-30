from dataclasses import dataclass

import test_ttlcache  # noqa: F401  (installs the dependency stubs)
from app import prompt_options


@dataclass
class Options:
    initial_prompt: str | None = None
    hotwords: str | None = None


class Model:
    options = Options()


def test_applies_then_restores():
    model = Model()
    original = model.options
    try:
        with prompt_options(model, " Um, so. ", "Stephen"):
            assert model.options == Options("Um, so.", "Stephen")
            raise RuntimeError("transcription failed")
    except RuntimeError:
        pass
    assert model.options is original


def test_blank_values_change_nothing():
    model = Model()
    original = model.options
    with prompt_options(model, "  ", None):
        assert model.options is original
