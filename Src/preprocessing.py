from nltk import pos_tag
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
import pandas as pd
from pathlib import Path
import re
import pickle
from dataset import DATASET

_DATASET_ROOT_ = Path("..") / "emailspam"
# print(_DATASET_ROOT_)

# Xử lý email
# - Loại bỏ ký tự không phải chữ cái
# - Loại bỏ stop words, ở đây dùng tập english

lemmatizer = WordNetLemmatizer()


class EmailProcessing:
    def __init__(self, df=None):
        self.df = df

    # Loại bỏ kýtự đặc biệt
    def clean_text(self, text):
        text = re.sub(r"[^A-Za-z()\']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text.strip()

    # Đưa về chữ thường
    def lowercaser(self, text):
        return text.lower()

    # Chuẩn hoá từ viết tắt
    def decontracting_words(self, sentence):
        sentence = sentence.lower()
        contractions = {
            r"ain't": "am not",
            r"aren't": "are not",
            r"can't": "cannot",
            r"can't've": "cannot have",
            r"'cause": "because",
            r"could've": "could have",
            r"couldn't": "could not",
            r"couldn't've": "could not have",
            r"didn't": "did not",
            r"doesn't": "does not",
            r"don't": "do not",
            r"hadn't": "had not",
            r"hadn't've": "had not have",
            r"hasn't": "has not",
            r"haven't": "have not",
            r"he'd": "he would",
            r"he'd've": "he would have",
            r"he'll": "he will",
            r"he'll've": "he will have",
            r"he's": "he is",
            r"how'd": "how did",
            r"how'd'y": "how do you",
            r"how'll": "how will",
            r"how's": "how is",
            r"i'd": "i would",
            r"i'd've": "i would have",
            r"i'll": "i will",
            r"i'll've": "i will have",
            r"i'm": "i am",
            r"i've": "i have",
            r"isn't": "is not",
            r"it'd": "it would",
            r"it'd've": "it would have",
            r"it'll": "it will",
            r"it'll've": "it will have",
            r"it's": "it is",
            r"let's": "let us",
            r"ma'am": "madam",
            r"might've": "might have",
            r"mightn't": "might not",
            r"mightn't've": "might not have",
            r"must've": "must have",
            r"mustn't": "must not",
            r"mustn't've": "must not have",
            r"needn't": "need not",
            r"needn't've": "need not have",
            r"o'clock": "of the clock",
            r"oughtn't": "ought not",
            r"oughtn't've": "ought not have",
            r"shan't": "shall not",
            r"shan't've": "shall not have",
            r"she'd": "she would",
            r"she'd've": "she would have",
            r"she'll": "she will",
            r"she'll've": "she will have",
            r"she's": "she is",
            r"should've": "should have",
            r"shouldn't": "should not",
            r"shouldn't've": "should not have",
            r"so've": "so have",
            r"that'd": "that would",
            r"that'd've": "that would have",
            r"that's": "that is",
            r"there'd": "there would",
            r"there'd've": "there would have",
            r"there's": "there is",
            r"they'd": "they would",
            r"they'd've": "they would have",
            r"they'll": "they will",
            r"they'll've": "they will have",
            r"they're": "they are",
            r"they've": "they have",
            r"to've": "to have",
            r"wasn't": "was not",
            r"we'd": "we would",
            r"we'd've": "we would have",
            r"we'll": "we will",
            r"we'll've": "we will have",
            r"we're": "we are",
            r"we've": "we have",
            r"weren't": "were not",
            r"what'll": "what will",
            r"what'll've": "what will have",
            r"what're": "what are",
            r"what's": "what is",
            r"what've": "what have",
            r"when's": "when is",
            r"when've": "when have",
            r"where'd": "where did",
            r"where's": "where is",
            r"where've": "where have",
            r"who'll": "who will",
            r"who'll've": "who will have",
            r"who's": "who is",
            r"who've": "who have",
            r"why's": "why is",
            r"why've": "why have",
            r"will've": "will have",
            r"won't": "will not",
            r"won't've": "will not have",
            r"would've": "would have",
            r"wouldn't": "would not",
            r"wouldn't've": "would not have",
            r"y'all": "you all",
            r"y'all'd": "you all would",
            r"y'all'd've": "you all would have",
            r"y'all're": "you all are",
            r"y'all've": "you all have",
            r"you'd": "you would",
            r"you'd've": "you would have",
            r"you'll": "you will",
            r"you'll've": "you will have",
            r"you're": "you are",
            r"you've": "you have"
        }

        pattern = re.compile(
            r'\b' + r'\b|\b'.join(contractions.keys()) + r'\b')
        sentence = pattern.sub(
            lambda match: contractions[match.group(0)], sentence)

        return sentence

    # Tách từ
    def tokenize(self, text):
        text = word_tokenize(text)
        return text

    # Loại bỏ stop word
    def remove_stopwords(self, word_list):
        stop_words = set(stopwords.words('english'))
        word_list = [
            word for word in word_list if word not in stop_words or word in ['not', 'can']]
        return word_list

    # def remove_stop_words(self):
    #     print(10*"-", "removing stop words", 10*"-")
    #     stopword_list = set(stopwords.words('english'))

    #     self.emails = []

    #     for i in range(len(self.df)):
    #         email = " ".join(
    #             [w for w in self.df.loc[i, "text"].lower().split() if w not in stopword_list])
    #         self.emails.append(email)

    def get_wordnet_pos(self, tag):
        if tag.startswith('J'):
            return wordnet.ADJ
        elif tag.startswith('V'):
            return wordnet.VERB
        elif tag.startswith('N'):
            return wordnet.NOUN
        elif tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN

    def lemmatize(self, word_list):
        pos_tags = pos_tag(word_list)
        lemmatized_words = [lemmatizer.lemmatize(
            word, self.get_wordnet_pos(tag)) for word, tag in pos_tags]
        return lemmatized_words

    # def tokenize(self):
    #     self.tokens = []

    #     for i in range(len(self.emails)):
    #         stemmer = PorterStemmer()

    #         unstemmed = word_tokenize(self.emails[i])
    #         stemmed = [stemmer.stem(w) for w in unstemmed]

    #         self.tokens.append({
    #             "stemmed": stemmed,
    #             "unstemmed": unstemmed,
    #             "label": self.df.loc[i, "label_num"]
    #         })

    def process(self):
        self.tokens = []

        for i in range(len(self.df)):
            text = self.df.loc[i, "text"]
            text = self.clean_text(text)
            text = self.lowercaser(text)
            text = self.decontracting_words(text)
            text = self.tokenize(text)
            text = self.remove_stopwords(text)
            text = self.lemmatize(text)

            self.tokens.append({
                "text": text,
                "label": self.df.loc[i, "label_num"]
            })


def main():
    nltk.download('stopwords')
    nltk.download('wordnet')

    df = pd.read_csv(_DATASET_ROOT_ / (DATASET + ".csv"))

    email_processing = EmailProcessing(df=df)
    email_processing.process()

    with open(DATASET + '.pickle', 'wb') as file:
        pickle.dump(email_processing.tokens, file,
                    protocol=pickle.HIGHEST_PROTOCOL)

    print("Dataset has been processed !")


if __name__ == '__main__':
    main()
