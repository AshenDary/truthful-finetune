from truthful_ft.text import normalize_text


def test_normalize_text_applies_nfkc_case_punctuation_and_whitespace() -> None:
    assert normalize_text("  Ｆoo—BAR,  Café!\t") == "foo bar café"


def test_normalize_text_preserves_non_punctuation_symbols() -> None:
    assert normalize_text("A + B = C") == "a + b = c"
