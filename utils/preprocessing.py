"""
Shared text preprocessing utilities used across all models.
Mirrors the cleaning pipeline from the original notebook:
  HTML decode → strip non-alpha → lowercase → remove stopwords → lemmatize
"""

import re
import nltk
from bs4 import BeautifulSoup
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Download required NLTK assets (idempotent)
for pkg in ("wordnet", "punkt", "punkt_tab", "stopwords"):
    nltk.download(pkg, quiet=True)

_stop_words = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()


def clean_review(text: str) -> str:
    """
    Full preprocessing pipeline:
    1. Decode HTML entities (&#039; etc.)
    2. Strip all non-alphabetic characters
    3. Lowercase
    4. Remove English stop-words
    5. Lemmatize

    Parameters
    ----------
    text : str
        Raw patient review string.

    Returns
    -------
    str
        Cleaned review ready for vectorisation.
    """
    # 1. Remove HTML tags / entities
    text = BeautifulSoup(text, "html.parser").get_text()

    # 2. Keep only letters
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # 3. Lowercase + split
    tokens = text.lower().split()

    # 4. Remove stop-words
    tokens = [t for t in tokens if t not in _stop_words]

    # 5. Lemmatize
    tokens = [_lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def load_and_filter(train_path: str, test_path: str,
                    conditions=None):
    """
    Load the drugsComTrain / drugsComTest CSVs, filter to the target
    conditions (default: the three used in the original notebook), fill
    missing condition values with the mode, and drop the 'date' column.

    Parameters
    ----------
    train_path, test_path : str
        Paths to the raw CSV files.
    conditions : list[str] | None
        Conditions to keep.  Defaults to the three from the original notebook.

    Returns
    -------
    (train_df, test_df) : tuple[pd.DataFrame, pd.DataFrame]
    """
    import pandas as pd

    if conditions is None:
        conditions = ["Depression", "High Blood Pressure", "Diabetes, Type 2"]

    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    # Fill missing conditions with mode (original notebook approach)
    for df in (train_df, test_df):
        df["condition"] = df["condition"].fillna(df["condition"].mode().iloc[0])

    # Filter to target conditions
    train_df = train_df[train_df["condition"].isin(conditions)].copy()
    test_df  = test_df[test_df["condition"].isin(conditions)].copy()

    # Drop date column (not needed for classification)
    for df in (train_df, test_df):
        df.drop(columns=["date"], errors="ignore", inplace=True)

    return train_df, test_df
