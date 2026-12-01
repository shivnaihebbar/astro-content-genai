# Astronomy Content Generation Assistant (ESE Applied GenAI mini project)

**Domain:** Space Exploration | **Text source:** NASA public-domain articles | **Images:** Galaxy10 DECaLS (astroNN, 10 galaxy classes)

## What this project does
- **Text:** NASA corpus, BPE vs WordPiece tokenisation, my own temperature/top-k sampler on GPT-2, GPT-2 fine-tuning, BERT novelty and on-domain classifier.
- **Images:** fully connected GAN to DCGAN, convolutional VAE, forward diffusion by hand, Stable Diffusion guidance x steps study, CNN evaluation, copying check.
- **Personal twist 0:** prompt-format study (GPT-2 with vs without the template `Topic: <label> | Description: <text>`).
- **App:** a Gradio app (`app.py`) that refines a prompt with the fine-tuned GPT-2, draws it with Stable Diffusion, shows the CNN predicted class and the BERT similarity.

## Personal parameters (R = 8330)
| Seed | Top-k | LR | Resolution | GAN latent | VAE beta | Twist | T | Schedule | N images |
|---|---|---|---|---|---|---|---|---|---|
| 8330 | 40 | 5e-5 | 64 px | 100 | 2 | 0 | 500 | cosine | 1000 |

## Links
- GitHub repository: <paste link>
- Gradio app (temporary public link, about 1 week): <paste link printed by the last notebook cell>
- Saved model weights (Google Drive): <paste link>
- Report PDF: `report/report.pdf`

## How to run
1. Open `notebooks/ESE_GenAI_2548330.ipynb` in Google Colab with a **T4 GPU**.
2. Add `HF_TOKEN` in Colab Secrets (only if Stable Diffusion asks for it). No token is stored in this repo.
3. Put `data/own_sentences.txt` into `MyDrive/esem_genai/data/` and run all cells. Numbers are written to `outputs/results.json`.
4. The last cell clones this repo and launches `app.py`. To run the app on its own: `pip install -r requirements.txt` then `python app.py --models-dir models --share`.

## Repository layout
```
app.py                    Gradio app
notebooks/                end-to-end Colab notebook
data/                     own_sentences.txt, nasa_sentences.txt, sources.csv (with licence column), crawl_log.csv
outputs/                  figures, tables, results.json
report/                   report.pdf, scanned hand-written working
MODEL_CARD.md  AI_USE.md  model card and AI-use declaration
```

## Data sources and licences
- NASA articles: NASA content is generally public domain under NASA's media usage guidelines, with third-party material excepted. Every sentence is listed with its URL, licence note and retrieval date in `data/sources.csv`; pages mentioning copyright or permission were skipped.
- Galaxy10 DECaLS (astroNN): images from the DECaLS survey, labels from Galaxy Zoo volunteers. <check and write the dataset's licence/terms from the astroNN and Galaxy Zoo pages>
- Models: GPT-2 small, BERT base uncased, Stable Diffusion v1.5 (check each model's licence on its Hugging Face page).

## Results (fill from outputs/results.json)
| Item | Value |
|---|---|
| GPT-2 validation perplexity before / after | <fill> |
| BERT on-domain classifier test accuracy | <fill> |
| CNN test accuracy (trained on what) | <fill> |
| Twist 0: perplexity and on-domain rate, plain vs template | <fill> |

## Limitations
Small data (1000 images at 64 px), GPT-2 small can state false facts, Stable Diffusion images are illustrations and not scientific data. See `MODEL_CARD.md`.
