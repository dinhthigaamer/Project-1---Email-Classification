from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfProcessor:
    def __init__(self, corpus):
        self.tfidf = TfidfVectorizer(
            tokenizer=lambda x: x,
            preprocessor=lambda x: x,
            max_features=5000, min_df=3, max_df=0.9, ngram_range=(1, 2))
        self.tfidf.fit(corpus)

    def transform(self, X):
        return self.tfidf.transform(X).toarray()
