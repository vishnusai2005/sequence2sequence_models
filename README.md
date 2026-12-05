# English → French Neural Machine Translation: Seq2Seq (Encoder–Decoder LSTM) in PyTorch

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Seq2Seq-EE4C2C)
![Task](https://img.shields.io/badge/Task-Machine%20Translation-6f42c1)
![Hardware](https://img.shields.io/badge/Trained%20on-Apple%20Silicon%20(MPS)-black)
![Status](https://img.shields.io/badge/Status-Baseline%20%2B%20Honest%20Audit-orange)

> A from-scratch, end-to-end **neural machine translation** pipeline: raw bilingual text goes in, a trained encoder–decoder LSTM comes out, and every design decision, failure mode and open defect is documented openly.

---

## 1. Executive Summary (for recruiters, hiring managers and non-specialists)

Machine translation is the technology behind multilingual customer support, global product localisation and cross-border communication. This project rebuilds its foundational architecture, the **sequence-to-sequence (Seq2Seq) model**, entirely by hand in PyTorch, without pre-trained models or translation libraries.

| What I built | Why it matters |
|---|---|
| Full data pipeline: cleaning, tokenisation, vocabulary, padding, batching | Shows I can take messy real-world text to a model-ready dataset |
| Encoder–Decoder LSTM (~8.6 M parameters) with teacher forcing | Shows I understand the architecture that preceded the Transformer, not just API calls |
| Training loop with gradient clipping and loss tracking | Shows engineering discipline (stable training, reproducible seed) |
| Greedy-decoding inference engine | Shows I can turn a trained network into a working translator |
| **A candid audit of my own work** (Section 8) | Shows I diagnose, quantify and report defects instead of hiding them |

**Headline result, stated honestly:** the model learns the training data very well (train loss 5.68 → 0.19) but **generalises poorly** (best validation loss 3.49 at epoch 8, rising to 4.04 by epoch 20). Qualitative translations are mostly incorrect. This is a **baseline and learning artefact**, not a production system, and the audit below explains why and exactly how I would fix it.

---

## 2. Project at a Glance

| Item | Detail |
|---|---|
| Task | English → French sentence translation |
| Dataset | Tatoeba / Anki bilingual pairs (`fra.txt`): **149,861** sentence pairs |
| Subset used | **30,000** random pairs (20.0 %), seed 42 |
| Train / validation split | 25,500 / 4,500 (85 / 15), 399 / 71 batches of 64 |
| English vocabulary | 6,461 tokens (incl. `<pad>`, `<unk>`, `<start>`, `<end>`) |
| French vocabulary | 18,165 tokens |
| Architecture | 1-layer LSTM encoder + 1-layer LSTM decoder, context passed via final hidden/cell state |
| Embedding / hidden size | 128 / 256 |
| Parameters | ≈ 8.61 M (computed from the configuration above) |
| Loss / optimiser | Cross-entropy (padding ignored) / Adam, lr = 1e-3, gradient clip 1.0 |
| Epochs / batch size | 20 / 64 |
| Hardware | Apple Silicon GPU via PyTorch MPS |
| Inference | Greedy decoding, max 30 tokens |

---

## 3. Pipeline

```mermaid
flowchart LR
    A[fra.txt<br/>149,861 pairs] --> B[Random subset<br/>30,000 pairs]
    B --> C[Clean + lowercase<br/>add &lt;start&gt; / &lt;end&gt;]
    C --> D[Vocabulary<br/>EN 6,461 / FR 18,165]
    D --> E[Pad + batch<br/>DataLoader, bs=64]
    E --> F[LSTM Encoder<br/>packed sequences]
    F -->|final h, c| G[LSTM Decoder<br/>teacher forcing]
    G --> H[Linear + Softmax<br/>French vocab]
    H --> I[Greedy decoding<br/>at inference]
```

### Key engineering details

- **Text cleaning:** lower-casing, a regex that retains French accented characters (`àâçéèêëîïôûùüÿñæœ`) and basic punctuation, whitespace normalisation.
- **Teacher-forcing targets:** the decoder input is `<start> + sentence`, the target is `sentence + <end>` (shifted by one position).
- **Padding done correctly:** `pad_packed`-style handling via `pack_padded_sequence(..., enforce_sorted=False)` in the encoder so the LSTM does not consume pad tokens; `ignore_index=PAD_ID` in the loss so padding never contributes to the gradient.
- **Dynamic padding:** a custom `collate_fn` pads each batch only to its own maximum length (e.g. 17 source / 23 target tokens in the sampled batch) instead of a global maximum.
- **Training stability:** gradient-norm clipping at 1.0, fixed random seed (42) for the subset and the split.

---

## 4. Model Architecture

```
English tokens ──► Embedding(6461→128) ──► LSTM(128→256) ──► (h, c)   ← "context" of the sentence
                                                                │
<start> + French tokens ──► Embedding(18165→128) ──► LSTM(128→256, init=(h,c)) ──► Linear(256→18165) ──► logits
```

| Component | Parameters |
|---|---|
| Encoder embedding | 827,008 |
| Encoder LSTM | 395,264 |
| Decoder embedding | 2,325,120 |
| Decoder LSTM | 395,264 |
| Output projection | 4,668,405 |
| **Total** | **≈ 8,611,061** |

The whole source sentence is compressed into a single fixed-size vector pair `(h, c)`. This **information bottleneck** is the well-known limitation of vanilla Seq2Seq and is the motivation for attention (see Roadmap).

---

## 5. Training Results

Loss is token-level cross-entropy. Perplexity = e^loss.

| Epoch | Train loss | Val loss | Val perplexity |
|---:|---:|---:|---:|
| 1 | 5.6835 | 4.8799 | 131.6 |
| 4 | 2.9866 | 3.7051 | 40.7 |
| **8 (best)** | 1.4846 | **3.4936** | **32.9** |
| 12 | 0.7323 | 3.5904 | 36.2 |
| 16 | 0.3644 | 3.8064 | 45.0 |
| 20 (final) | 0.1892 | 4.0432 | 57.0 |

![Loss curves](assets/loss_curve.png)
<!-- Export the notebook's loss plot to assets/loss_curve.png before pushing -->

**Interpretation.** Validation loss bottoms out at epoch 8 and then climbs by about 15.7 % while training loss keeps falling toward zero. This is textbook **overfitting**: with a 30,000-sentence subset and a large 18k-word output layer, the network memorises training pairs. The notebook correctly flags this, but the final weights come from epoch 20, the *worst* validation point (see audit item A2).

---

## 6. Qualitative Results (greedy decoding, as saved in the notebook)

**Short sentences**

| English | Reference | Model output |
|---|---|---|
| he forgot her name. | il a oublié son nom. | il a oublié |
| tom didn't leave mary. | tom n'a pas quitté mary. | tom n'a pas de boston. |
| you won't regret this. | tu ne vas pas le regretter. | vous ne le pas. |
| he seemed really nervous. | il semblait vraiment nerveux. | il semblait |
| i started it. | je l'ai démarré. | je l'ai |

**Long sentences**

| English | Reference | Model output |
|---|---|---|
| i want life to be the way it was before. | je veux que la vie soit comme avant. | je veux la nourriture. |
| i wake up at six, but i don't get out of bed until seven. | je me réveille à six heures, mais je ne sors pas du lit avant sept heures. | je me réveille à la route. |
| there are nine girls and three boys in the library. | il y a neuf filles et trois garçons dans la bibliothèque. | il y a trois minutes. |

**Honest reading:** 0 of the 10 saved examples is an exact match. The model gets sentence openings right (`il a oublié`, `je me réveille`, `il y a`) and then drifts or stops early, a pattern consistent with both the fixed-vector bottleneck and the inference defect described in audit item A1. No BLEU or accuracy score was computed, so there is currently no single quantitative translation-quality number.

---

## 7. What This Project Demonstrates

- **Deep-learning fundamentals:** encoder–decoder design, teacher forcing, LSTM state handoff, packed sequences, masked loss.
- **NLP data engineering:** cleaning, special tokens, frequency-thresholded vocabularies, UNK handling, dynamic-padding collation.
- **PyTorch proficiency:** custom `Dataset` / `DataLoader`, `nn.Module` composition, gradient clipping, `@torch.no_grad()` inference, Apple-Silicon (MPS) device selection.
- **Scientific honesty:** recognising overfitting from curves, documenting failure cases, and auditing my own code (below).

---

## 8. Honest Audit: Known Issues and Planned Corrections

I audit every project I publish. The items below are real defects in this notebook, ranked by impact. Items marked **(code review)** were identified by reading the code and have not yet been re-run after a fix.

### A. Correctness issues

| # | Issue | Impact | Fix |
|---|---|---|---|
| **A1** | **Inference feeds the full growing sequence while also carrying the decoder state forward.** In `translate_vanilla`, `cur` accumulates every generated token and is passed to `model.decoder(cur, h, c)`, but `h, c` are already the state *after* the previous tokens. Earlier tokens are therefore re-processed on top of an already-advanced state, which does not match training and can corrupt later predictions. **(code review)** | High: likely contributes to the drifting and early-stopping outputs, so the qualitative results in Section 6 may understate what the trained weights can do | Feed only the last token each step: `cur = torch.tensor([[next_id]], device=device)` |
| **A2** | **The "model saved" message is a `print`, not a save.** The cell prints `Training complete. Model saved as 'seq2seq_checkpoint.pt'` but no `torch.save(...)` call exists in the notebook. | High: nothing persisted; the claim is misleading | Add `torch.save(model.state_dict(), "seq2seq_checkpoint.pt")` |
| **A3** | **No early stopping or best-checkpoint tracking.** Best validation loss (3.4936) occurs at epoch 8; the final model (epoch 20) is at 4.0432. | High: the deployed weights are about 15.7 % worse in validation loss than the best seen | Save the state dict whenever validation loss improves; stop after N epochs without improvement |
| **A4** | **French `min_freq=2` is effectively `min_freq=1`.** The vocabulary is built from `fra_in + fra_out`, so every sentence is counted twice. A word that occurs once in the corpus reaches a count of 2 and is kept. This inflates the French vocabulary to 18,165 (vs 6,461 English) and the output layer (about 4.7 M parameters, over half the model). | Medium: more overfitting, rare-word noise | Build the French vocabulary from one side only (e.g. `fra_out_sents`) |

### B. Evaluation and data-hygiene issues

| # | Issue | Impact | Fix |
|---|---|---|---|
| **B1** | **Qualitative examples are drawn from the full 30k subset (`data`), not from the validation split.** About 85 % of any sample is training data. | Medium: examples are not a clean generalisation test | Sample from `val_data` indices only |
| **B2** | **Possible train/validation leakage.** The dataset contains many English sentences with several French translations (about 30,339 English strings repeat in the full file), and the split is random at pair level. The vocabulary is also built before the split. | Medium: validation loss may be optimistic | Split by unique English source sentence; build vocabularies from the training split only |
| **B3** | **No translation-quality metric.** Only loss and hand-picked examples are reported. | Medium | Add corpus BLEU (e.g. `sacreBLEU`) on a held-out set |
| **B4** | **Tokenisation attaches punctuation to words** (e.g. `où.` and `anywhere.` are single tokens), so the same word appears as several vocabulary entries. | Medium: sparser vocabulary, weaker learning | Split punctuation into separate tokens |
| **B5** | **Curly apostrophes are deleted by the cleaning regex.** About 616 French lines use `’`, which is turned into a space and splits words such as *l’homme*. | Low | Normalise `’` → `'` before cleaning |

### C. Code-quality issues

| # | Issue | Fix |
|---|---|---|
| **C1** | `translate_vanilla` is defined twice (a stale duplicate cell). | Remove the first definition |
| **C2** | Unused imports (`math`, `os`, `numpy`, `urllib.request`) and an unused `packed_out` variable in the encoder. | Remove |
| **C3** | Typo in output label (`"ENglish vocab size"`) and case-section titles claim *"Vanilla usually better"* for short sentences, which the saved outputs do not support. | Correct the strings |
| **C4** | The overfitting "observation" is a hard-coded `print`, not computed from the curves. | Compute the best epoch programmatically and report it |
| **C5** | The notebook reads `fra.txt` from the working directory with no download or path configuration; `fra.txt` has a third (attribution) column that is silently discarded by `[:2]`. | Add a `DATA_DIR` constant and a short data-preparation note |

---

## 9. Roadmap

1. Apply fixes A1–A4 and re-run; report the before/after change in outputs and validation loss.
2. Add corpus **BLEU** on a clean validation set and a small hand-graded sample.
3. Add **beam search** to replace greedy decoding.
4. Add **Bahdanau / Luong attention** to remove the fixed-vector bottleneck.
5. Move to **subword tokenisation** (BPE or SentencePiece) to shrink the vocabulary and handle rare words.
6. Scale from 30k to the full 149k pairs and add dropout and a 2-layer encoder/decoder.
7. Stretch goal: compare against a small **Transformer** baseline.

---

## 10. Repository Structure

```
.
├── seq2seq.ipynb          # Full pipeline: data → model → training → inference
├── fra.txt                # Tatoeba English–French pairs (tab-separated)
├── assets/
│   └── loss_curve.png     # Exported training/validation loss plot
└── README.md
```

## 11. How to Run

```bash
git clone <your-repo-url>
cd <your-repo>
pip install torch numpy matplotlib scikit-learn jupyter
jupyter notebook seq2seq.ipynb
```

- Place `fra.txt` in the same folder as the notebook.
- The device is selected automatically (`mps` on Apple Silicon, otherwise CPU). On NVIDIA hardware, change the device line to prefer `cuda`.
- Expect training time to depend strongly on hardware; the notebook runs 20 epochs.

---

## 12. Data Attribution

Sentence pairs come from the [Tatoeba Project](https://tatoeba.org), distributed through [ManyThings.org / Anki](https://www.manythings.org/anki/) under a Creative Commons Attribution licence. Please retain this attribution if you redistribute `fra.txt` or derived data.

---

## 13. About the Author

**Vishnusai Vydhyam**: Final-year B.Tech student, Computer Science Engineering (AI & ML), Mohan Babu University, Tirupati (graduating 2027). Seeking **Machine Learning, Data Science and AI Engineer** fresher / internship roles.

- LinkedIn: https://www.linkedin.com/in/vishnusai-vydhyam/
- GitHub: https://github.com/vishnusai2005
- Email: vishnusaivydhyam@gmail.com

*If this project is useful or interesting to you, a ⭐ on the repository is appreciated. Feedback on the audit items is very welcome.*
