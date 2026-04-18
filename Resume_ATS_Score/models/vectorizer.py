"""
Vectorization module using TF-IDF for resume-JD matching.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from models.preprocess import TextPreprocessor


class ResumeVectorizer:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.tfidf = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            analyzer='word'
        )
        self.is_fitted = False

    def fit_transform(self, texts: list) -> np.ndarray:
        """Fit vectorizer and transform texts."""
        processed = [self.preprocessor.preprocess(t) for t in texts]
        matrix = self.tfidf.fit_transform(processed)
        self.is_fitted = True
        return matrix

    def transform(self, texts: list) -> np.ndarray:
        """Transform texts using fitted vectorizer."""
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Call fit_transform first.")
        processed = [self.preprocessor.preprocess(t) for t in texts]
        return self.tfidf.transform(processed)

    def get_feature_names(self) -> list:
        """Get feature names from TF-IDF."""
        if not self.is_fitted:
            return []
        return self.tfidf.get_feature_names_out().tolist()

    def get_top_keywords(self, text: str, top_n: int = 15) -> list:
        """Extract top keywords from a single text."""
        if not self.is_fitted:
            processed = self.preprocessor.preprocess(text)
            # Simple frequency-based fallback
            words = processed.split()
            freq = {}
            for w in words:
                freq[w] = freq.get(w, 0) + 1
            return sorted(freq, key=freq.get, reverse=True)[:top_n]

        processed = self.preprocessor.preprocess(text)
        vector = self.tfidf.transform([processed])
        feature_names = self.tfidf.get_feature_names_out()
        scores = zip(feature_names, np.asarray(vector.todense()).ravel())
        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
        return [word for word, score in sorted_scores[:top_n] if score > 0]

    def vectorize_single(self, text: str) -> np.ndarray:
        """Vectorize a single document."""
        processed = self.preprocessor.preprocess(text)
        # Standalone vectorizer for single doc
        local_tfidf = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        return local_tfidf.fit_transform([processed])
