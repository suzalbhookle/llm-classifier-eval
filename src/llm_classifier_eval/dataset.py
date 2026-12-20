import pandas as pd
from sklearn.datasets import fetch_20newsgroups

CATEGORY_MAP = {
    "comp.sys.mac.hardware": "hardware_support",
    "comp.os.ms-windows.misc": "os_software",
    "rec.autos": "automotive",
    "sci.med": "medical_info",
}


def clean_to_dataframe(raw_data) -> pd.DataFrame:
    # Converting raw data into dataframe
    df = pd.DataFrame(
        {
            "text": raw_data.data,
            "raw_target": [raw_data.target_names[i] for i in raw_data.target],
        }
    )

    # Map original label to clean labels
    df["label"] = df["raw_target"].map(CATEGORY_MAP)
    df = df.drop(columns=["raw_target"])

    # Cleaning whitespaces
    df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()

    # Drop rows with low word counts
    df = df[df["text"].str.len() >= 40].reset_index(drop=True)

    # Truncate to 1200 character to keep llm size predictable
    df["text"] = df["text"].str.slice(0, 1200)

    return df


def load_and_split_data(test_per_class: int | None = 15, seed: int = 42):
    """Return (train_df, test_df).

    test_per_class=None returns the full cleaned test split instead of a stratified sample.
    """
    categories = list(CATEGORY_MAP.keys())

    # Fetching the data without metadata leakage
    raw_train = fetch_20newsgroups(
        subset="train", categories=categories, remove=("headers", "footers", "quotes")
    )
    raw_test = fetch_20newsgroups(
        subset="test", categories=categories, remove=("headers", "footers", "quotes")
    )

    train_df = clean_to_dataframe(raw_train)
    test_df = clean_to_dataframe(raw_test)

    if test_per_class is None:
        return train_df, test_df

    # Stratified sampling: Get exactly `test_per_class` rows for each label
    stratified_test = (
        test_df.groupby("label", group_keys=False)
        .sample(n=test_per_class, random_state=seed)
        # Shuffle so a run cut short (quota, credits) still covers every class
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )

    return train_df, stratified_test


if __name__ == "__main__":
    train, test = load_and_split_data(test_per_class=15)

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)} (Should be exactly 60)")
    print("\nSample test rows:")
    print(test.head())
