import numpy as np


class GloveProcessor:
    def __init__(self, glove_path, embedding_dim=100):
        """
        glove_path: đường dẫn file glove.6B.100d.txt
        embedding_dim: số chiều vector (50, 100, 200, 300)
        """
        self.embedding_dim = embedding_dim
        self.glove_path = glove_path
        self.embeddings = self.load_glove()

    def load_glove(self):
        """
        Load file GloVe vào dictionary {word: vector}
        """
        print("Loading GloVe...")
        embeddings = {}
        with open(self.glove_path, 'r', encoding='utf8') as f:
            for line in f:
                parts = line.strip().split()
                word = parts[0]
                vector = np.asarray(parts[1:], dtype='float32')
                embeddings[word] = vector
        print("Done! Loaded", len(embeddings), "word vectors.")
        return embeddings

    def sentence_to_matrix(self, tokens):
        """
        Convert danh sách token thành ma trận (n_tokens × embedding_dim)
        Token không có trong từ điển sẽ dùng vector 0.
        """
        matrix = []
        for tok in tokens:
            vec = self.embeddings.get(tok, np.zeros(self.embedding_dim))
            matrix.append(vec)
        return np.array(matrix)

    def sentence_to_vector(self, tokens):
        """
        Convert token → vector trung bình (cho ML models)
        => output: numpy vector (embedding_dim,)
        """
        matrix = self.sentence_to_matrix(tokens)
        if len(matrix) == 0:
            return np.zeros(self.embedding_dim)
        mean_vec = np.mean(matrix, axis=0)
        max_vec = np.max(matrix, axis=0)
        return np.concatenate([mean_vec, max_vec])

    def batch_to_vectors(self, list_of_token_lists):
        return np.array([
            self.sentence_to_vector(tokens)
            for tokens in list_of_token_lists
        ])
