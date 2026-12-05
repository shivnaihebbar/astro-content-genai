# Model Card: Astronomy Content Generation Assistant

## 1. Models

| Model | Base model | Training performed for this project | Key settings / results |
|---|---|---|---|
| Text generator | GPT-2 small (pretrained) | Fine-tuned on the collected NASA astronomy and space-exploration sentence corpus | Learning rate 5e-5; 2 epochs; custom top-k sampler (top-k 40). Plain fine-tuning reduced validation perplexity from 50.91 to 25.16 and test perplexity from 52.47 to 24.81. |
| Text embedder and domain checker | BERT base uncased (pretrained; BERT weights not fine-tuned) | Mean-pooled BERT embeddings were used to train a logistic-regression on-domain classifier | Test accuracy: 98.37%. |
| Image generator | DCGAN (trained from scratch) | Generator and discriminator trained on Galaxy10 DECaLS images | Latent dimension 100; 64 x 64 images; 300 epochs; Adam learning rate 2e-4 and beta1 0.5. |
| Image generator | Convolutional VAE (trained from scratch) | Encoder and decoder trained on Galaxy10 DECaLS images | Latent dimension 100; beta 2.0; 64 x 64 images; 200 epochs. |
| Image generator (pretrained) | Stable Diffusion v1.5 | Used without fine-tuning | Seed 8330; guidance scales 3 and 7.5; 25 and 50 inference steps; 512 x 512 output images. |
| Galaxy classifier | Residual CNN (trained from scratch) | Trained to classify the 10 Galaxy10 morphology categories; test-time augmentation averages predictions from transformed versions of an image | Test accuracy: 83.20% on 2,661 held-out images. The CNN training split contained 12,415 images (not 1,000). |

## 2. Intended Use

The application is intended for educational demonstrations of astronomy-related text and image generation. A user enters a galaxy idea; GPT-2 refines the text, Stable Diffusion creates an illustrative image, the CNN predicts a likely galaxy morphology class, and BERT compares the original and refined prompts.

The application is suitable for learning, demonstrations and creative exploration. It is not a scientific astronomy tool.

## 3. Out-of-Scope Uses

- Presenting AI-generated images as genuine telescope or survey observations.
- Treating GPT-2 output as verified scientific information.
- Using the CNN prediction as an authoritative classification of real galaxies.
- Using generated content for scientific conclusions, research measurements or operational decisions.

## 4. Data

**Text data:** NASA mission and science articles collected at sentence level from NASA websites. The notebook records 1,105 unique NASA sentences, split into 972 training, 121 validation and 123 test sentences. The project code also refers to a separate file for student-written sentences (`data/own_sentences.txt`); the presence and final count of that file should be checked in the submitted project folder.

**Image data:** Galaxy10 DECaLS, containing 17,736 RGB galaxy images originally sized 256 x 256 pixels. The notebook uses a stratified split of 12,415 training, 2,660 validation and 2,661 test images. Images are resized to 64 x 64 for the image models and classifier. The notebook's personal parameter includes a target of 1,000 images, but the recorded executed data-loading output shows that the models were given the full 12,415-image training split.

## 5. Evaluation

### Text generation

| Evaluation | Recorded result |
|---|---|
| GPT-2 validation perplexity | 50.91 before fine-tuning; 25.16 after plain fine-tuning |
| GPT-2 test perplexity | 52.47 before fine-tuning; 24.81 after plain fine-tuning |
| Structured-template perplexity | Validation: 24.51; test: 23.70 |
| Decoding: greedy | Distinct-2: 0.466; repetition rate: 0.417 |
| Decoding: temperature 0.5 | Distinct-2: 0.793; repetition rate: 0.144 |
| Decoding: temperature 1.0 | Distinct-2: 0.971; repetition rate: 0.007 |
| Decoding: temperature 1.5 | Distinct-2: 0.958; repetition rate: 0.016 |
| Decoding: top-p 0.9 | Distinct-2: 0.984; repetition rate: 0.003 |
| Personal twist: plain vs. structured prompt | On-domain rate: 0.98 vs. 1.00; structured-template adherence: 1.00; distinct-2: 0.839 vs. 0.861 |

### Image generation and classification

- Galaxy10 CNN test accuracy: **83.20%** (macro precision 0.81, macro recall 0.82 and macro F1 0.82).
- Stable Diffusion target-class accuracy under the CNN: **10% (2 of 20 images)**. This is only an indicative score because Stable Diffusion images differ in appearance from the real Galaxy10 survey images used to train the CNN.
- Mean CNN confidence on generated samples: real test images 0.850; DCGAN 0.699; VAE 0.829. These confidence values do not directly measure image quality.
- Copying check on 50 generated images (25 DCGAN and 25 VAE): mean nearest-training-image pixel distance 4.05; real unseen-image calibration mean 5.76; 23 of 50 generated images were closer to a training image than 95% of real unseen images. These are flags for manual review, not proof of copying.

## 6. Bias and Data Considerations

Galaxy10 DECaLS represents galaxies from one survey and does not cover every possible galaxy appearance equally. Class sizes are imbalanced; the Cigar Shaped Smooth category is the smallest in the held-out test set. The labels are based on volunteer classifications and may contain disagreement or errors. In the model's test results, Disturbed galaxies were the most difficult class (40.12% per-class accuracy), while In-between Round Smooth reached 96.38%.

The text corpus mainly reflects NASA's mission coverage and writing style, so its subject matter and tone are not representative of all astronomy sources. The notebook's keyword-based topic labels can also assign broad or imperfect categories to sentences. The BERT domain score measures similarity to the classifier's training-domain examples; it does not establish factual correctness.

## 7. Misuse Risks and Mitigations

**Risks:** Generated galaxy images may be mistaken for real observations. GPT-2 small may produce fluent but incorrect astronomy statements. CNN predictions may be over-trusted, especially when the generated image differs from the real survey images used for training.

**Mitigations:** The application displays the notice **“AI-generated, not scientific data.”** Users should verify factual statements against reliable astronomy sources, treat the CNN output as a prediction rather than ground truth, and never use generated images as observational evidence.

## 8. Limitations

- The text corpus is relatively small and focused mainly on NASA material.
- GPT-2 small can produce irrelevant or factually incorrect continuations. Because the refined prompt retains much of the original text, a high BERT similarity score is expected and should be interpreted as a drift check, not proof of factual accuracy.
- GAN training was not perfectly stable. DCGAN discriminator and generator losses fluctuated during training; for example, between epochs 175 and 200, discriminator loss increased from 0.867 to 1.230 while generator loss decreased from 1.870 to 1.098. This reflects the adversarial balance changing during training.
- Images are generated and processed at relatively low resolution for the Galaxy10 models (64 x 64). Stable Diffusion outputs are 512 x 512 but are resized before CNN classification.
- CNN scores for Stable Diffusion images are affected by domain shift and should be treated as indicative only.
- The experiments use a fixed seed (8330) and a single main data split. Small differences, including those in the prompt-format experiment, should not be over-generalised.
- The nearest-neighbour copying check is a screening method. A flagged image requires human review and is not, by itself, evidence of memorisation or copying.

---

**Responsible-use statement:** This system is an educational content-generation demonstration. Its generated text and images are not scientific data, and its model predictions must not be treated as verified astronomical findings.
