![Status](https://img.shields.io/badge/status-Completed-brightgreen)
![Field](https://img.shields.io/badge/field-Natural%20Language%20Processing-blue)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Sparse_SVD-8CAAE6?logo=scipy&logoColor=white)
![gensim](https://img.shields.io/badge/Gensim-GloVe_%26_FastText-A8324E)


# Statistical Language Modelling — Zipf's Law, N-Grams, PMI & Word Vectors

This project implements the classical statistical NLP pipeline from scratch: corpus preprocessing and Zipfian frequency analysis, an n-gram language model with additive smoothing and text generation, pointwise mutual information as a test of the unigram independence assumption, and two families of word vectors (count-based + SVD vs. pretrained GloVe/FastText). Everything is built on the NLTK **Brown Corpus** (English, ~1.2M tokens) and the NLTK **Indian Language Corpus** (Hindi & Marathi), so that every method can be stress-tested on a large English corpus *and* a small non-English one.

## Background / Context

Before neural language models, most of NLP rested on counting. This project works through that foundation end to end, and uses each method's failure modes to motivate the next one.

**Zipf's law.** In natural language, the frequency of a word is approximately inversely proportional to its rank in the frequency table:

$$f(r) \propto \frac{1}{r^\alpha}, \qquad \alpha \approx 1$$

On log-log axes this is visible as (approximately) a straight line, which is a property that holds remarkably well across languages and genres, and which explains why almost all corpora are dominated by a handful of function words and a very long tail of hapaxes.

**N-gram language models.** An n-gram model approximates the probability of a token given its full history by conditioning on only the previous $n-1$ tokens (the Markov assumption):

$$P(w_n \mid w_1^{n-1}) \approx P(w_n \mid w_{n-N+1}^{n-1}) = \frac{C(w_{n-1}, w_n)}{C(w_{n-1})}$$

The maximum-likelihood estimate assigns zero probability to any unseen n-gram, so **additive (add-$\alpha$) smoothing** redistributes mass over the whole vocabulary:

$$P(w_n \mid w_{n-1}) = \frac{C(w_{n-1}, w_n) + \alpha}{C(w_{n-1}) + \alpha \cdot |V|}$$

**Pointwise mutual information.** PMI measures how much more often two words co-occur than independence would predict:

$$\text{pmi}(w_1, w_2) = \log \frac{P(X_t = w_1, X_{t+1} = w_2)}{P(X_t = w_1) \cdot P(X_{t+1} = w_2)} \approx \log \frac{C(w_1 w_2) \cdot N}{C(w_1) \cdot C(w_2)}$$

A value of 0 means the two events are independent, which is exactly the assumption a unigram model makes about every adjacent pair. **PPMI** clips negative values to zero, on the reasoning that reliable evidence of *unrelatedness* requires far more data than evidence of relatedness.

**Word vectors.** Both representations here follow the distributional hypothesis ("you shall know a word by the company it keeps"), but differ in how they get there: a raw bigram co-occurrence matrix compressed with truncated SVD, versus pretrained GloVe vectors trained on ~6B tokens with a global log-bilinear objective.

## Project Overview

The repository contains three notebooks, each self-contained.

### 1. `text_processing.ipynb` — Preprocessing & Zipf's law

A custom normalization pipeline was written rather than using an off-the-shelf tokenizer, so that every decision is explicit:

- lowercasing, to collapse case variants and reduce sparsity
- apostrophe stripping, with `n't` mapped to `not` so that **negation is not silently destroyed** by tokenization
- trailing periods removed from abbreviations
- hyphenated compounds split into constituents (`mid-day` → `mid`, `day`), balancing the sparsity of treating compounds as unique types against the information loss of discarding them
- purely numeric tokens dropped, alphabetic and alphanumeric tokens kept

For the full corpus and for two sub-selections (Brown: *lore* and *romance*; Indian: *Hindi* and *Marathi*) the notebook computes token count, type count, word count, mean words per sentence, mean word length, and lemma count (WordNet lemmatizer), runs a POS tagger and reports the ten most frequent tags, and plots rank-frequency curves on both linear and log-log axes.

### 2. `NGram_Language_Modelling.ipynb` — N-gram LM & word vectors

A self-contained `NGramModel` class handling unigrams, bigrams and trigrams:

| Component | Implementation |
|---|---|
| `tokenize()` | Dual-path: accepts either a raw string with explicit `<s>`/`</s>` markers, or NLTK's sentence-list format (start/end tokens injected automatically). Tokens containing digits are mapped to a `<num>` type. |
| `generate_ngrams()` | Sentence-independent slicing with $n-1$ start-padding, so no n-gram straddles a sentence boundary. |
| `count_frequencies()` | Raw n-gram counts. |
| `calculate_probabilities()` | Context counts derived from the n-gram counts; the unigram case is handled uniformly by keying on the empty tuple `()`. |
| `get_probability()` | Single entry point for add-$\alpha$ smoothed conditional probability, shared by probability calculation and generation. |
| `generate_text()` | Proportional sampling from the smoothed next-token distribution, with `<UNK>` mapping for out-of-vocabulary prompts, a max-length cap, and a "patience" counter over `</s>` tokens. |

The second half builds word vectors two ways: a full bigram co-occurrence matrix reduced to 2D with truncated SVD (`scipy.sparse.linalg.svds`), and pretrained `glove-wiki-gigaword-200` vectors loaded via gensim, projected with the same routine. Since GloVe has no coverage for Devanagari script, Hindi is handled separately with 300-dimensional FastText Common Crawl vectors. The notebook then probes the embedding space directly: polysemy via nearest neighbours, synonym/antonym cosine distances, vector-arithmetic analogies, and gender bias.

### 3. `pointwise_mutual_info.ipynb` — Testing the independence assumption

PMI and PPMI computed over all successive word pairs in the Brown corpus, reusing the unigram and bigram counts from the n-gram model. Words (not pairs) occurring fewer than 10 times are excluded to avoid the well-known low-count PMI blow-up, and sentence boundary tokens are filtered out. Both metrics are run on the full corpus and on a 100-sentence subset to see how the ranking degrades with corpus size.

## Results & Conclusions

### Zipf's law holds — in both languages

<p align="center">
  <img src="figures/1_zipf_brown_loglog.png" width="420">
  <img src="figures/2_zipf_indian_loglog.png" width="420"><br>
  <em>Figure 1 — Left: Brown corpus. Right: Indian corpus.</em>
</p>

<p align="center">

</p>

Both corpora produce the expected near-linear log-log curve. The genre comparison is informative: *romance* shows higher lexical diversity and a wider spread of low-frequency words, while *lore* concentrates mass on a smaller set of terms — consistent with more informational, topic-specific language. The distributions are therefore shaped not only by general properties of language but also by the editorial choices, time period, and genre conventions baked into the corpus.

The non-English corpus is where the preprocessing pipeline visibly breaks. Lowercasing, contraction handling, and WordNet lemmatization are all English-specific; WordNet does not model Hindi or Marathi morphology at all, and the English POS tagger is unusable, so the corpus's own pre-annotated tags were used instead. Lemma statistics for the Indian corpus should be read with that caveat.

### Smoothing trades sharpness for coverage

On the small corpus, unsmoothed MLE produces badly overconfident estimates — e.g. $P(\text{of} \mid \text{investigation}) = 1/1 = 1.0$, purely because the context was seen exactly once. Increasing $\alpha$ shrinks probabilities by roughly two orders of magnitude, since the denominator gains $\alpha \cdot |V|$:

| Bigram | $\alpha = 0$ | $\alpha = 0.5$ | $\alpha = 1.0$ |
|---|---|---|---|
| (`<s>`, the) | 0.2700 | 0.0556 | 0.0315 |
| (the, fulton) | 0.0385 | 0.0118 | 0.0074 |
| (fulton, county) | 0.4286 | 0.0159 | 0.0087 |

The drop is not a bug: with a vocabulary far larger than the observed bigram inventory, most of the mass necessarily moves to unseen events. The interesting effect is *relative*: `(fulton, county)` falls much further than `(the, fulton)`, because a high-probability estimate resting on very few observations is exactly what smoothing is supposed to distrust.

### Generation exposes the limits of a bigram model

Greedy decoding collapsed immediately into short, repeated sentences, so generation was switched to proportional sampling. Prompted with *"the jury"*, the bigram model produces:

> the jury raises principal issued filed signatures than seemed constitution visit announced smell approve ala. relative director aug. signatures p. highway petition

Locally the transitions are plausible; globally there is no coherence at all. This is the Markov assumption made visible: the model captures shallow syntactic regularities (sentence-final punctuation, common function-word sequences) but has no mechanism for long-range dependency or semantics, since its entire representation of "meaning" is a co-occurrence count.

### The unigram independence assumption fails in both directions

| | Pairs | Interpretation |
|---|---|---|
| **Highest PMI** (> 16) | *hong kong*, *viet nam*, *puerto rico*, *anionic binding*, *wtv antigen* | Multi-word expressions and domain terms that are effectively single concepts; near-total mutual dependence. |
| **Lowest PMI** | (*the*, *to*), (*to*, *of*), (*the*, *.*) | Individually very frequent tokens whose joint probability the unigram model massively overestimates; grammar forbids the combination. |

The two tails are the same finding from opposite ends. Independence is violated where words bind into fixed expressions, *and* where syntax forbids adjacency. Since natural language is structured throughout by syntax and semantics, essentially every adjacent pair violates the assumption to some degree.

Comparing PMI to PPMI: the top-ranked pairs are **identical** under both metrics on both corpora, and the two differ only in the low-scoring tail, where PPMI floors everything at zero. PPMI is generally preferred precisely because that discarded tail is the least reliable part of the signal — negative PMI values require far more data to estimate stably than positive ones.

### Count-based vs. prediction-based embeddings

<p align="center">
  <img src="figures/3_svd_cooccurrence_brown.png" width="430">
  <img src="figures/4_glove_brown.png" width="430"><br>
  <em>Figure 3 — 2D SVD projections of the same 20 probe words (family / science / sports / body parts). Left: bigram co-occurrence counts from Brown. Right: pretrained GloVe-200.</em>
</p>

The probe words were chosen as four semantically distinct groups. With raw co-occurrence counts, body-part and family terms form loose clusters, but science and sports terms scatter. With GloVe, all four groups separate cleanly. Three factors explain the gap:

1. **Data volume.** Brown yields ~1.15M bigrams; GloVe was trained on ~6B tokens over a 400k vocabulary. Most Brown word pairs have near-zero counts, leaving SVD almost no signal to compress.
2. **Frequency domination.** Raw counts are dominated by frequency, not meaning — `the` and `a` co-occur with nearly everything, so their vectors are enormous and the leading singular directions end up encoding frequency rather than semantics. GloVe's log-weighted objective explicitly downweights this.
3. **Context window.** The count-based matrix uses only immediate bigram neighbours; GloVe uses a window of 10, capturing words that appear *near* each other rather than strictly adjacent.

The same experiment on the Indian corpus clusters poorly under *both* methods (Figure 4). The corpus contributes only ~48k bigrams — roughly 4% of Brown — which explains the count-based failure. But pretrained FastText Hindi vectors do not fix it either, which points to a different cause: the corpus is news text about cricket, war and politics, so all 20 probe words occupy a narrow, similar region of the space. The two directions of maximum *global* variance are not the directions that separate them; whatever distinguishes cricket vocabulary from war vocabulary lives in dimensions that the 2D projection discards.

<p align="center">
  <img src="figures/5_fasttext_hindi.png" width="450"><br>
  <em>Figure 4 — Hindi probe words from pretrained FastText (300D), SVD-reduced to 2D and normalized.</em>
</p>

One visual artefact worth naming: the GloVe projections form a ring, the count-based ones do not. This is entirely due to unit-normalizing the reduced vectors: every point is pushed onto the unit circle. Removing the normalization step makes the ring disappear, confirming the cause. In the unnormalized count-based plot the spread along the first principal component simply reflects how much variance that direction captures, which is in turn dominated by raw frequency.

### What the embedding space actually encodes

**Polysemy is a weighted average, not a set of senses.** Querying nearest neighbours for *bank* returns only finance (`banks`, `banking`, `financial`, `credit`, `lending`, `monetary`, `loans`, `investment`): the river sense is entirely absorbed. *Spring* and *match* behave the same way. Only *light* surfaces multiple senses at once: illumination (`bright`, `dark`, `sunlight`, `sky`), weight (`heavy`, `lighter`), and colour (`blue`, `color`, `colored`) — because no single context type is frequent enough to dominate. A static embedding is a frequency-weighted average over senses, so a minority sense is simply overwritten.

**Antonyms can beat synonyms.** Cosine distance places *warm* closer to *cold* than to *hot*, despite *hot* being the semantic near-synonym. Antonyms are near-perfectly substitutable in context ("the soup was warm/cold") and frequently co-discussed, while *hot* ranges across contexts (*hot topic*, *hot dog*) that *warm* never enters. These models capture **distributional** similarity and use it as a proxy for semantic similarity, the two come apart exactly here.

**The vectors carry the corpus's gender bias.** The analogy probes return sharply asymmetric results:

- `man + profession − woman` → *reputation, professions, skill, skills, ethic, business, respected, practice, regarded, life*
- `woman + profession − man` → *professions, practitioner, teaching, nursing, vocation, teacher, practicing, educator, physicians, professionals*

The male direction returns abstract prestige and status; the female direction returns a narrow set of concrete, historically female-dominated caregiving and teaching roles. The embeddings are not inventing this, rather they are compressing an existing textual imbalance into a numerical form that downstream systems (résumé screening being the obvious case) will happily inherit. Documented mitigations include corpus rebalancing via counterfactual gender swapping, geometric debiasing by projecting profession vectors orthogonal to an identified gender direction (Bolukbasi et al., 2016), and moving to contextual models where a token's representation is updated by its sentence rather than fixed in advance.

**Overall conclusions:** counting gets you surprisingly far: Zipfian structure, collocation discovery via PMI, and rough semantic clustering all fall out of frequency statistics alone. What counting cannot give you is long-range dependency, sense disambiguation, or any separation of *semantic* similarity from *distributional* similarity, and each of those limits shows up concretely in the results above.

## Repository Structure
```
project-root/
├── text_processing.ipynb              # Preprocessing pipeline, corpus statistics, Zipf's law
├── NGram_Language_Modelling.ipynb     # N-gram LM, smoothing, generation, word vectors
├── pointwise_mutual_info.ipynb        # PMI & PPMI analysis
├── brown_100.txt                      # 100-sentence Brown subset used for the small-corpus runs
├── results/                           # Generated output files (unigrams.txt, bigrams.txt, ...)
├── figures/                           # Result figures
└── README.md
```

## Usage

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Upload to Google Colab & Run

## References

- Jurafsky, D. & Martin, J. H. (2026). *Speech and Language Processing*, 3rd edition (draft). https://web.stanford.edu/~jurafsky/slp3
- Pennington, J., Socher, R. & Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. *EMNLP*. https://nlp.stanford.edu/pubs/glove.pdf
- Bolukbasi, T., Chang, K. W., Zou, J. Y., Saligrama, V. & Kalai, A. T. (2016). Man is to computer programmer as woman is to homemaker? Debiasing word embeddings. *NeurIPS 29*.
- Bird, S., Klein, E. & Loper, E. *Natural Language Toolkit*. https://www.nltk.org/