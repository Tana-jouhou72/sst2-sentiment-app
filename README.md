**English** | [日本語](README.ja.md)

# SST-2 Sentiment Classifier (BERT)

A terminal app that classifies English sentences as **positive** or **negative**, using a BERT model I fine-tuned with a **custom PyTorch training loop** (no `Trainer` API). The app runs locally or inside Docker.

```
$ docker run -it --rm sst2-sentiment
Loading model...
Type a sentence (or 'q' to quit):
> it is not bad
positive (99.94%)
> it is not good
negative (99.91%)
```

**Model on Hugging Face:** [TanaPeacer/sst2-bert-sentiment](https://huggingface.co/TanaPeacer/sst2-bert-sentiment)

## Results

Accuracy on the SST-2 validation set (872 sentences):

| Training data | Validation accuracy |
|---|---|
| 5,000-sentence subset | 89.8% |
| Full training set (67,349 sentences) | **93.2%** |

For reference, the original BERT paper reports about 93% on SST-2 for BERT-base.

## How it works

1. **Data:** [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue): movie-review sentences labeled negative (0) or positive (1)
2. **Tokenization:** `bert-base-uncased` tokenizer with truncation; padding is done per batch (dynamic padding with `DataCollatorWithPadding`)
3. **Model:** `bert-base-uncased` with a new 2-class classification head
4. **Training:** custom PyTorch loop with AdamW (lr 5e-5), a linear learning-rate schedule, batch size 32, 2 epochs, on a Colab T4 GPU
5. **Evaluation:** accuracy on the validation set
6. **Deployment:** model uploaded to the Hugging Face Hub; the app loads it with a `transformers` pipeline and runs in a Docker container

## Run it

### With Docker (recommended)

```bash
git clone https://github.com/Tana-jouhou72/sst2-sentiment-app.git
cd sst2-sentiment-app
docker build -t sst2-sentiment .
docker run -it --rm sst2-sentiment
```

### Without Docker

```bash
git clone https://github.com/Tana-jouhou72/sst2-sentiment-app.git
cd sst2-sentiment-app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predict.py
```

The first run downloads the model (about 440 MB).

## Limitations

- **Only two classes.** Neutral or mixed sentences are forced into positive or negative, usually with low confidence (e.g. "it is normal" → negative, 59.8%).
- **Typos can fool it.** "i like and hat it" is classified as positive with high confidence, because "hat" carries no sentiment.
- **Validation used as the test set.** SST-2 test labels are hidden by the GLUE benchmark, so the reported accuracy is on the validation set. It was not used for tuning.
- **Domain.** Trained on movie reviews, so it may be less accurate on other kinds of text.

## Project structure

```
sst2-sentiment-app/
├── sst2_fine_tuning.ipynb  # training notebook (Colab)
├── predict.py        # terminal app
├── requirements.txt  # Python dependencies (pinned versions)
├── Dockerfile        # container build recipe
├── .dockerignore
└── .gitignore
```

## What I learned

- Building a full fine-tuning pipeline by hand: tokenization, DataLoaders, forward pass, `loss.backward()`, optimizer and scheduler steps
- Why dynamic padding saves computation, and why `model.eval()` and `torch.no_grad()` matter during evaluation
- Debugging real errors, such as dataset IDs that now require a namespace (`nyu-mll/glue`) and slicing a dataset returning a dict instead of a Dataset
- Packaging an ML model as an app: Hugging Face Hub for weights, Docker for a reproducible environment
