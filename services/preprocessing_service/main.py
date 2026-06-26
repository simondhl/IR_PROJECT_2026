import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

class TextPreprocessor:
    def __init__(self):

        self.lemmatizer = WordNetLemmatizer()
        
        self.stop_words = set(stopwords.words('english'))
        
        self.translator = str.maketrans('', '', string.punctuation)

    def process(self, text: str) -> list:

        if not text:
            return []

        text = text.lower()
        # print("text:", text)

        text = text.translate(self.translator)
        # print("text:", text)

        tokens = word_tokenize(text)
        # print("text:", tokens)

        processed_tokens = []
        for word in tokens:
            if word not in self.stop_words:
                lemmatized_word = self.lemmatizer.lemmatize(word)
                processed_tokens.append(lemmatized_word)
        # print("text:", processed_tokens)
        return processed_tokens

# Code for testing
if __name__ == "__main__":

    import ir_datasets
    print("Loading dataset...")
    dataset = ir_datasets.load("beir/quora/test")
    
    preprocessor = TextPreprocessor()
    
    count = 0
    for doc in dataset.docs_iter():
        original_text = doc.text
        cleaned_tokens = preprocessor.process(original_text)
        
        print(f"doc_id ({doc.doc_id})")
        print(f"original_text: {original_text}")
        print(f"cleaned_tokens: {cleaned_tokens}\n" + "-"*50)
        
        count += 1
        if count == 3:
            break