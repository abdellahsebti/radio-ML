# Paper Blueprint & Checklist (Style Guide from Reference PDF)

This companion guide explains how `docs/paper_draft.md` mirrors the structure and scientific discipline of the reference paper (*Linux as the Integration Layer for Edge AI*, Kherroubi & Larabi), and lists the exact equations, figures, and experiments we will plug in once your Telegram dataset finishes downloading and training starts.

---

## Why the Reference PDF Works So Well

1. **System-first framing:** Instead of claiming a brand-new neural network, it states clearly what *is* the contribution (the reproducible contract/pipeline) and what is a workload (the pretrained backbones).
2. **Honest validity separation:** It explicitly divides **hardware/pipeline-invariant properties** from **dataset- or emulation-bound numbers**—this immediately signals scientific maturity.
3. **Provenance figure (`Fig. 1`):** Color-coding what *you wrote* vs. what *you adapted* makes the scope crystal clear to reviewers.
4. **Compact pseudocode (`Algorithm 1`):** Summarizes the entire execution contract in ~15 lines so a reader understands the pipeline at a glance.
5. **Decision table (`Table I`):** Pairs every technical choice with a crisp, defensible reason.
6. **Direct Limitations + Roadmap:** Owns real weaknesses up front (weak labels, curation bias, missing external validation) instead of hiding them.

---

## Equations to Add Once Training Starts

We will insert these cleanly in LaTeX inside Section III-D / Section V-A:

1. **Inverse-frequency class weight** for class $c \in \{1, \dots, K\}$:
   $$w_c = \frac{N}{K \cdot n_c}$$
2. **Weighted Cross-Entropy Loss** over a mini-batch of size $B$:
   $$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} w_{y_i} \log \frac{\exp(z_{i, y_i})}{\sum_{k=1}^{K} \exp(z_{i, k})}$$
3. **Cosine Annealing Learning-Rate Schedule:**
   $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T_{\max}}\pi\right)\right)$$
4. **Grad-CAM Spatial Activation Map** for target class $c$ and feature maps $A^k$ of target conv layer:
   $$\alpha_k^c = \frac{1}{Z} \sum_{u} \sum_{v} \frac{\partial Y^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k} \alpha_k^c A^k\right)$$
5. **Evaluation Metrics:** Per-class Precision, Recall, Macro-F1, and One-vs-Rest ROC-AUC.

---

## Figures to Generate & Embed

- **Fig. 1 — System Architecture & Provenance Diagram:** Two-color diagram showing Telegram scraper, label curation, splitter, PyTorch trainer, Grad-CAM engine, and FastAPI server (green = written by us, blue = adapted upstream libraries).
- **Fig. 2 — Dataset Distribution Bar Chart:** Counts per diagnostic class in `train / val / test` splits (highlighting class imbalance).
- **Fig. 3 — Training Curves:** Epoch-by-epoch train vs. validation loss, Macro-F1, and ROC-AUC from `outputs/training_history.json`.
- **Fig. 4 — Confusion Matrix:** Generated directly by `python -m src.evaluate` (`outputs/confusion_matrix.png`).
- **Fig. 5 — Qualitative Grad-CAM Panel:** Side-by-side input CXR, raw heatmap, correct prediction overlay, and 1–2 failure-case overlays (just like Figs. 2–3 in the reference PDF).

---

## Tables to Populate

- **Table I:** Already populated (Design choices and rationale).
- **Table II:** Pipeline artifacts and exact file/checkpoint sizes (`MB` / `KB`).
- **Table III:** Backbone ablation (`DenseNet121` vs. `ResNet50` vs. `EfficientNet-B0`) on the exact same held-out test split, with inference latency both with and without Grad-CAM.

---

## Next Step When Download Finishes

Share:
1. Total rows in `data/raw/dataset.csv` and a few sample rows showing `author_diagnosis_text` / `all_comments_text`.
2. Whether you want **single-label** or **multi-label** classes based on what appears in the comments.

From there we will clean the labels, run training, generate all figures automatically, fill every `[TBD]` in `docs/paper_draft.md`, and optionally export a publication-ready IEEE two-column PDF using LaTeX.
