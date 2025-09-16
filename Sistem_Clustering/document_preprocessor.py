import re
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

class DocumentPreprocessor:
    def __init__(self):
        stopword_factory = StopWordRemoverFactory()
        stemmer_factory = StemmerFactory()
        self.stop_words = set(stopword_factory.get_stop_words())
        self.stemmer = stemmer_factory.create_stemmer()

    def tokenize(self, text):
        # Tokenisasi sederhana berbasis spasi
        return text.split()

    def preprocess_documents(self, docs):
        processed_docs = []
        for doc in docs:
            # Lowercase dan hilangkan karakter non-alfabet
            doc = doc.lower()
            doc = re.sub(r'[^a-z\s]', '', doc)

            # Tokenisasi
            tokens = self.tokenize(doc)

            # Stopword removal
            tokens = [token for token in tokens if token not in self.stop_words]

            # Stemming setiap token
            stemmed_tokens = [self.stemmer.stem(token) for token in tokens]

            # Gabungkan kembali hasil token
            cleaned_doc = ' '.join(stemmed_tokens)
            cleaned_doc = re.sub(r'\s+', ' ', cleaned_doc).strip()

            processed_docs.append(cleaned_doc)
        return processed_docs
