# Lab 13 — Information Retrieval for RAG — Solution

**Hadi Muneer Abu Allairat — 2230005761**

Fork of [MohammedMosuily/NLP_lab_13](https://github.com/MohammedMosuily/NLP_lab_13). The
instructor's two notebooks are untouched; my work is in the two files named `*_Solution_*`.

| File | Covers |
|---|---|
| `Lab13_Part_1_Solution_Information_Retrieval_for_RAG.ipynb` | Part 1, both student exercises |
| `Lab13_Part_2_Solution_Search_and_Retrieval.ipynb` | Part 2, both practice questions |

Both notebooks are committed **with all outputs saved**, so they can be read on GitHub without
being run. Every number quoted in the prose was printed by a cell in the same notebook.

## What the solutions add beyond the exercises

**Part 1** — the two exercises, plus the reason Exercise 2 behaves oddly: the query
`"document representation"` scores exactly 0.000 against all six documents, because the
collection only ever says `documents` and `representations` in the plural and `TfidfVectorizer`
does no stemming. Changing `k` therefore changes nothing meaningful, since the ranking is the
reverse-index fallback from an all-zero tie. Also measures the sparsity claim (42 of 234
positions filled, 82.1% zeros) and shows that out-of-vocabulary query terms are dropped with no
warning.

Note: Exercise 1 asks you to "use `search()`", but Part 1 never defines it — it first appears in
Part 2, so following Part 1 alone raises `NameError`. The solution defines it.

**Part 2** — the two practice questions, plus empirical tests of two claims the sheet makes but
does not check:

- **Sparse vs dense.** §2 says TF-IDF matches words rather than meanings. I built a dense
  retriever (`all-MiniLM-L6-v2`, mean-pooled through plain `transformers`) and ran both over six
  paraphrased queries: Precision@1 was **1/6 sparse against 4/6 dense**, MRR 0.408 against 0.833,
  with 4 of the 6 sparse queries scoring 0.000 on every document. Dense also fails twice, and six
  self-written queries are not a benchmark — both caveats are stated in the notebook.
- **Retrieval as the R in RAG.** Part 1 closes by saying retrieved documents can be passed to a
  language model, so I did it with `flan-t5-small`. *"What do transformers use to understand
  words?"* answers **"symphony"** closed-book and **"self-attention"** with retrieved context;
  same model, same seed, same decoding.
- **The cost of a retriever that cannot report failure.** Asked *"What causes a volcano to
  erupt?"*, TF-IDF scores 0.000 everywhere, hands over two unrelated documents by index
  fallback, and the model answers *"Cosine similarity measures how similar two text vectors
  are"* — fluent, grounded in a real document, and irrelevant. §4's zero-score filter is what
  prevents this.

Practice question 2's answer covers all three reasons the rebuild is needed, including the one
the question is pointing at: adding a 7th document changes the IDF of terms already present
(`words` and `documents` move from 1.8473 to 1.9808), so the existing document vectors are
different numbers afterwards, not merely wider.

## Environment

scikit-learn 1.9.1, transformers 5.19.0, torch 2.6.0, numpy 2.3.3, Python 3.13.

The two Hugging Face models (`all-MiniLM-L6-v2`, 22.7M parameters, and `flan-t5-small`, 77.0M)
download on first run. Generation uses `set_seed(42)` with 4 beams and no sampling, and
`torch.manual_seed(42)` is set before embedding, so the saved outputs reproduce.
