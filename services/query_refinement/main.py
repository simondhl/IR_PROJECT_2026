import os
import sys
from spellchecker import SpellChecker
import nltk
from nltk.corpus import wordnet

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from services.preprocessing_service.main import TextPreprocessor

class QueryProcessor:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.spell_checker = SpellChecker()
        tech_words = ['api', 'django', 'python', 'restful', 'laravel', 'react', 'flutter', 'odoo']
        self.spell_checker.word_frequency.load_words(tech_words)

    def _correct_spelling(self, text: str) -> str:
        words = text.split()
        corrected_words = []
        misspelled = self.spell_checker.unknown(words)
        
        for word in words:
            if word in misspelled and self.spell_checker.correction(word) is not None:
                corrected_words.append(self.spell_checker.correction(word))
            else:
                corrected_words.append(word)
        return " ".join(corrected_words)

    def _expand_synonyms(self, tokens: list) -> list:
        expanded_tokens = list(tokens)
        for token in tokens:
            synonyms = []
            for syn in wordnet.synsets(token):
                for lemma in syn.lemmas():
                    syn_word = lemma.name().replace('_', ' ').lower()
                    if syn_word != token and syn_word not in synonyms:
                        synonyms.append(syn_word)
            expanded_tokens.extend(synonyms[:2])
        return list(set(expanded_tokens))

    def process_query(self, query: str, model_type: str):

        if not query or not query.strip():
            return [] if model_type.lower() in ["tfidf", "bm25"] else ""

        clean_query = self._correct_spelling(query)

        model_type_lower = model_type.lower()

        if model_type_lower in ["tfidf", "bm25"]:
            tokens = self.preprocessor.process(clean_query)
            expanded_tokens = self._expand_synonyms(tokens)
            return expanded_tokens

        elif model_type_lower == "embedding":
            return clean_query

        else:
            raise ValueError(f"Unknown model type: {model_type}. Choose from 'tfidf', 'bm25', 'embedding'")


# code for testing
if __name__ == "__main__":
    processor = QueryProcessor()

    test_queries = [
        "fastt computr",
        "quick vehicle",
        "    ",
        "python django restful api"
    ]
    
    for q in test_queries:
        print(f"\nRaw text: '{q}'")
        
        tfidf_result = processor.process_query(q, model_type="tfidf")
        print(f"  - [TF-IDF/BM25] -> {tfidf_result}")
        
        embedding_result = processor.process_query(q, model_type="embedding")
        print(f"  - [Embedding] -> '{embedding_result}'")  

