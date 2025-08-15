import nltk
from nltk import word_tokenize
from nltk.corpus import stopwords, brown
from nltk.stem import WordNetLemmatizer
import numpy as np
def preprocessed_text(text):
    text=text.lower()
    text_tokenized=word_tokenize(text)
    tokens=[word for word in text_tokenized if word.isalnum()]
    stop_words=set(stopwords.words('english'))
    tokens=[word for word in tokens if word not in stop_words]
    postag=nltk.pos_tag(tokens)
    lemmatizer=WordNetLemmatizer()
    lemmatized_tokens=[]
    for i in range(len(tokens)):
        if postag[i][1][0]=='J':
            POS='a'
        elif postag[i][1][0]=='R':
            POS='r'
        elif postag[i][1][0]=='V':
            POS='v'
        else:
            POS='n'
        lemmatized_tokens.append(lemmatizer.lemmatize(tokens[i],pos=POS))
    processed_text=' '.join(lemmatized_tokens)
    return processed_text
def avg_vector(tokens,preprocess_model):
    vectors=[preprocess_model.wv[word] for word in tokens if word in preprocess_model.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(preprocess_model.vector_size)