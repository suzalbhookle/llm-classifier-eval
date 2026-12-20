from types import SimpleNamespace

from llm_classifier_eval.dataset import CATEGORY_MAP, clean_to_dataframe


def _raw(texts, targets, names):
    """Shape of the Bunch returned by fetch_20newsgroups."""
    return SimpleNamespace(data=texts, target=targets, target_names=names)


NAMES = list(CATEGORY_MAP.keys())
LONG = "This is a long enough message about something specific. " * 2


def test_maps_newsgroups_to_clean_labels():
    df = clean_to_dataframe(_raw([LONG] * 4, [0, 1, 2, 3], NAMES))
    assert df["label"].tolist() == [CATEGORY_MAP[n] for n in NAMES]
    assert "raw_target" not in df.columns


def test_collapses_whitespace_and_strips():
    df = clean_to_dataframe(_raw(["  hello\n\n\tworld   " + LONG + "  \n"], [0], NAMES))
    text = df["text"].iloc[0]
    assert text.startswith("hello world ")
    assert text == text.strip()
    assert "  " not in text and "\n" not in text and "\t" not in text


def test_drops_short_texts_after_cleaning():
    # 39 visible chars padded with whitespace must still be dropped
    short = "   " + "x" * 39 + "\n\n\n"
    df = clean_to_dataframe(_raw([short, "y" * 40], [0, 1], NAMES))
    assert df["text"].tolist() == ["y" * 40]
    assert df.index.tolist() == [0]  # index is reset


def test_truncates_to_1200_chars():
    df = clean_to_dataframe(_raw(["z" * 5000], [0], NAMES))
    assert len(df["text"].iloc[0]) == 1200


def test_stratified_split_is_shuffled_and_deterministic():
    from llm_classifier_eval.dataset import load_and_split_data

    _, a = load_and_split_data(test_per_class=5)
    _, b = load_and_split_data(test_per_class=5)
    assert a.equals(b)
    assert a["label"].value_counts().tolist() == [5, 5, 5, 5]
    # Classes are interleaved, so a truncated run still sees more than one class
    assert a["label"].iloc[:8].nunique() > 1
