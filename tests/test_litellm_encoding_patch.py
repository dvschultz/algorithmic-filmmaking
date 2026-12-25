"""Exercise the actual LiteLLM fallback without loading the native extension."""

import sys
from types import ModuleType

from core import llm_client


def test_patch_installs_one_shared_fallback_when_tiktoken_is_missing(monkeypatch):
    monkeypatch.setattr(llm_client, "_litellm_encoding_patched", False)
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    litellm = ModuleType("litellm")
    for name in ("main", "_lazy_imports"):
        module = ModuleType(f"litellm.{name}")
        setattr(litellm, name, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "litellm", litellm)
    key = "litellm.litellm_core_utils.default_encoding"
    monkeypatch.setitem(sys.modules, key, None)

    llm_client.patch_litellm_encoding()
    fallback = litellm.encoding
    assert len(fallback.encode("abcdefgh", disallowed_special=())) == 2
    assert len(fallback.encode("")) == 1
    assert litellm._lazy_imports._default_encoding is fallback
    assert litellm.main._encoding_cache is fallback
    assert sys.modules[key].encoding is fallback

    llm_client.patch_litellm_encoding()
    assert litellm.encoding is fallback
