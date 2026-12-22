import re
from typing import List
from nltk.stem import PorterStemmer

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STEMMER = PorterStemmer()


def tokenize(text: str, use_stemming: bool = True) -> List[str]:
    tokens = _TOKEN_PATTERN.findall(text.lower())
    if use_stemming:
        return [_STEMMER.stem(tok) for tok in tokens]
    return tokens


if __name__ == "__main__":
    sample_query = "0-dimensional biomaterials show inductive properties."
    sample_doc = "New opportunities: the use of nanotechnologies to manipulate and track stem cells."

    print("Query (raw tokens):", tokenize(sample_query, use_stemming=False))
    print("Query (stemmed):   ", tokenize(sample_query, use_stemming=True))
    print("Doc   (stemmed):   ", tokenize(sample_doc, use_stemming=True))
