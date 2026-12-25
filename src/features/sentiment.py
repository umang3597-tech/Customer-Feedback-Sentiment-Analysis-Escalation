"""Word and character n-gram features; fit within training only."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def feature_union():
    """Return a sparse union capturing lexical and spelling cues."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=9000),
            ),
            (
                "char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3, max_features=10000),
            ),
        ]
    )
