import math      # for math.sqrt()
import re

import time      # for time.perf_counter(), this is used to measure how long adding words takes

import chromadb
import numpy as np



# ---------------------------------------------------------------------------
# Configuration

ARTICLE_PATH = "ny_article.txt"
DEFAULT_COLLECTION = "ny_article_default"
CUSTOM_COLLECTION = "ny_article_bag_of_letters"
CITIES_TRAIN_PATH = "train"
CITIES_VAL_PATH = "val"
CITIES_COLLECTION = "cities"
# set words to use
MAX_WORDS = 2000 # optionally consider using this to cap execution time
MAX_CITIES = 100  # optionally consider using this to cap execution time

# prepare the our chosen query, this is used in every search
# QUERY_TEXT = "financial"
QUERY_TEXT = "money"

# ---------------------------------------------------------------------------
# Part 0: Loading and tokenizing the New York Times article
def load_vocabulary(path=ARTICLE_PATH, max_words=MAX_WORDS):
    """Return up to max_words unique lowercase words from the article."""
    # read to loads all of the unique words in the file as a list, in the order they first appear. 
    # (errors="ignore" skips strange chara instead of crash)
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # words we've already add
    already_add = set()
    # save unique words in order
    vocab = []

    # lowercase each word and split on whitespace, but do not strip punctuation
    for token in text.lower().split():
        if token not in already_add:   # check if this word is first or not
            already_add.add(token)     # add it to the list
            vocab.append(token)   # keep it in order
            # break if it is over the limit
            if max_words is not None and len(vocab) >= max_words:
                break
    # return only the first max_words unique words
    return vocab

# ---------------------------------------------------------------------------
# Part 1: ChromaDB (default embedder)
def get_client():
    """Return an in-memory ChromaDB client (chromadb.EphemeralClient)."""
    return chromadb.EphemeralClient()


def create_collection(client, name, embedding_function=None):
    """Create and return a collection called name."""
    # remove old collections with the same name
    try:
        client.delete_collection(name)
    except Exception:
        pass
    #  leaving out the embedding_function argument and passing embedding_function=None 
    if embedding_function is None:
        # no argument, chromadb uses default embedding function
        return client.create_collection(name=name)
    return client.create_collection(name=name, embedding_function=embedding_function)


def add_words(collection, words):
    """Add each word to the collection with ids "word_0", "word_1", etc."""
    # ChromaDB limits how many items a single add() call can take, so add the words in batches
    batch_size = collection._client.get_max_batch_size()
    for start in range(0, len(words), batch_size):
        batch = words[start:start + batch_size]   # next chunk of words
        # ids = unique words, documents = the text chroma turns into vectors with its embedder.
        collection.add(ids=batch, documents=batch)
    return


def chroma_search(collection, query_text, k):
    """Return the k nearest words to query_text using Chroma's own search."""
    # uses ChromaDB’s library functions to find the k nearest neighbors of query_text
    results = collection.query(query_texts=[query_text], n_results=k)
    # zip() make pairs, so we can make pair words with distance 
    return list(zip(results["documents"][0], results["distances"][0]))


# ---------------------------------------------------------------------------
# Part 2: Custom embedder (bag of letters)

class BagOfLetters(chromadb.EmbeddingFunction):
    """Embed a word as 26 letter counts, e.g. "bee" -> [0, 1, 0, 0, 2, 0, ...].
        This extends chromadb.EmbeddingFunction to allow implementation into a ChromaDB collection"""

    def __init__(self):
        """Intentionally left blank, no action needed here"""
        # make blank from the instruction
        pass

    def __call__(self, input):
        """ Return one 26-dimension vector for each string in input"""
        embedding = []
        # It takes a list of texts and returns, for each text, a 26-dimension vector of its letter counts
        for i in range(len(input)):
            vector = [0] * 26
            for letter in input[i]:
                if letter.isalpha():
                    index = ord(letter.lower()) - ord('a')
                    if 0 <= index < 26: 
                        vector[index] += 1
            embedding.append(vector)
        #for text in input:
            # input means that words list

        return embedding

    @staticmethod
    def name():
        return "bag_of_letters"


# ---------------------------------------------------------------------------
# Part 3: Exact search
def load_all_vectors(collection):
    """Pull all of the collection's vectors out of ChromaDB.
    """
    for i in range(0, collection.count(), collection._client.get_max_batch_size()):
        batch = collection.get(ids=collection.get()["ids"][i:i + collection._client.get_max_batch_size()])
        for vector in batch["embeddings"]:
            yield vector
    return


def squared_l2_distance(vector_a, vector_b):
    """Return the squared L2 distance between two vectors."""
    return sum((a - b) ** 2 for a, b in zip(vector_a, vector_b))


def ranked_retrieval(query_text, data_vectors, embedding_function, k):
    """Return the k closest rows of data_vectors as (row, distance), closest first."""
    query_vector = embedding_function([query_text])[0]
    distances = [(i, squared_l2_distance(query_vector, vector)) for i, vector in enumerate(data_vectors)]
    return sorted(distances, key=lambda x: x[1])[:k]


# ---------------------------------------------------------------------------
# Main for demo prints here

# Print a table of (word, distance).
def print_results(title, results):
    print(f"\n{title}")
    for rank, (word, distance) in enumerate(results, start=1):
        print(f"  {rank:2}. {word:<25} {distance:.2f}")

def main():
    """Summary of the different parts, print each step to show output in your video"""
    # we will see the following number of the neighbers
    k = 5 
    #  state our chosen query_text and your ChromaDB version
    print("Basic information:")
    print(f"Query text      : {QUERY_TEXT}")
    print(f"ChromaDB version: {chromadb.__version__}")
    
    # Part 0: Processing the NYT article
    print("\n")
    print("Part 0: Processing the NYT article")
    words = load_vocabulary(ARTICLE_PATH, MAX_WORDS)
    print(f"Loaded {len(words)} unique words.")
    print(f"First 15: {words[:15]}")

    # Part 1: Using ChromaDB
    print("\n")
    print("Part 1: Using ChromaDB")
    client = get_client()
    print(f"Max batch size: {client.get_max_batch_size()}")
    # check without specifying an embedding function
    default_collection = create_collection(client, DEFAULT_COLLECTION)
    print(f"Default embedding function: ", f"{default_collection._embedding_function.__class__.__name__}")
    # check the time of "ChromaDB converts the words into vectors using its own embedding function."
    start = time.perf_counter()
    add_words(default_collection, words)
    default_add_time = time.perf_counter() - start
    print(f"Added {default_collection.count()} words in {default_add_time:.3f}s")
    # print the k nearest neighbors are the k vectors closest to the query, ranked by distance. 
    print_results(f"chroma_search, k={k}:", 
                    chroma_search(default_collection, QUERY_TEXT, k))


    

    return




if __name__ == "__main__":
    main()
