"""Shared text preprocessing for the emotion project (Person 1).

    from preprocess import clean_light, clean_text

clean_light(t): normalised text, words not lemmatised -> embeddings / BiLSTM / CNN
clean_text(t) : clean_light + lemmatisation           -> TF-IDF / Bag of Words
For DistilBERT use the original `text` column: it has its own tokenizer.
"""
import re
import emoji
import nltk
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer

for path, name in [("corpora/wordnet.zip", "wordnet"),
                   ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(name, quiet=True)

_lemmatizer = WordNetLemmatizer()
_KEEP = {"scared"}   # WordNet would turn "scared" into "scar"
_POS = {"J": "a", "V": "v", "N": "n", "R": "r"}
_CONTRACTIONS = [(r"\bcan't\b", "can not"), (r"\bwon't\b", "will not"), (r"n't\b", " not"),
                 (r"'re\b", " are"), (r"'ve\b", " have"), (r"'ll\b", " will"),
                 (r"'m\b", " am"), (r"'s\b", "")]


def clean_light(t):
    t = t.replace('""', '"').replace("\u2019", "'")          # normalise quotes
    t = emoji.demojize(t, delimiters=(" ", " ")).lower()      # emoji -> word, lowercase
    t = re.sub(r"http\S+|/?\b[ru]/\w+", " ", t)               # URLs, r/subreddit, u/user
    t = re.sub(r"\[(name|religion)\]", r" \1token ", t)       # dataset's anonymised placeholders
    for pattern, repl in _CONTRACTIONS:                       # don't -> do not (keeps negation)
        t = re.sub(pattern, repl, t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)                      # sooooo -> soo
    t = re.sub(r"[^a-z_!? ]", " ", t)                         # drop digits and other symbols
    t = re.sub(r"([!?])", r" \1 ", t)                         # keep ! and ? as tokens
    return " ".join(t.split())


def lemmatize(t):
    # Function words (is/POS outside J,V,N,R) are left as they are
    return " ".join(_lemmatizer.lemmatize(w, _POS[p[0]]) if p[0] in _POS and w not in _KEEP else w
                    for w, p in pos_tag(t.split()))


def clean_text(t):
    return lemmatize(clean_light(t))
