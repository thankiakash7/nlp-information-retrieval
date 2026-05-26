# NLP: Information Retrieval and Semantic Similarity

MSc Applied Natural Language Processing exam (955G5) — University of Sussex, 2026.

## What this project covers

Two notebooks covering core NLP methods for document similarity and semantic understanding.

---

### Notebook 1 — Document Similarity and Information Retrieval (`nlp_document_similarity.ipynb`)

Implements a TF-IDF information retrieval system from scratch using a small corpus of song lyrics.

**Covers:**
- Text preprocessing — tokenisation, case normalisation, stopword removal
- TF-IDF weighting (term frequency × inverse document frequency)
- Cosine similarity between query vector and document vectors
- Ranked retrieval — returning the most relevant document for a natural language query

Everything is implemented without using a library TF-IDF function — the goal is to understand exactly what the calculation does, not just call `TfidfVectorizer`.

---

### Notebook 2 — Semantic Tools: WordNet and CBOW (`nlp_semantic_tools.ipynb`)

Explores lexical semantic relationships using WordNet and distributional semantics using a CBOW (Continuous Bag of Words) model.

**Covers:**
- WordNet synsets, definitions, hypernyms, hyponyms
- Lowest Common Subsumer (LCS) — finding the most specific shared ancestor of two concepts
- Wu-Palmer similarity between word pairs
- CBOW word embeddings — training a simple neural language model on a small corpus
- Comparing distributional similarity with WordNet-based similarity

---

### Data — Propaganda Detection (`data/`)

The `propaganda_train.tsv` and `propaganda_val.tsv` files come from a 2023 propaganda detection dataset. Each row is a sentence labelled for propaganda technique. Included here as supporting reference material for the NLP module.

Source: [Propaganda detection workshop dataset](https://propaganda.math.unipd.it/)

---

## How to run

```bash
pip install nltk
```

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')
```

Then open either notebook in Jupyter and run all cells.

## Tech stack

- Python 3.x
- NLTK (tokenisation, stopwords, WordNet)
- NumPy (CBOW implementation)

---

*Part of my MSc Data Science portfolio. See more at [github.com/thankiakash7](https://github.com/thankiakash7)*
