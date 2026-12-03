# Deepfake Detector V2: Training on Messy Photos

Code for my TKS Iterate project: **[I Made My Deepfake Detector Tougher. It Still Isn't Enough.](https://medium.com/@abbadi.akshara/i-made-my-deepfake-detector-tougher-it-still-isnt-enough-ac2fbd68b72a)**
Part 1 (Build): [I Built a Deepfake Detector. One JPEG Save Broke It.](https://medium.com/@abbadi.akshara/i-built-a-deepfake-detector-one-jpeg-save-broke-it-ae832ef73019)
Live demo: [huggingface.co/spaces/abbadi-akshara/deepfake-detector](https://huggingface.co/spaces/abbadi-akshara/deepfake-detector)

## What it does
Trains three ResNet-18 real-vs-fake face detectors and tests how well they survive everyday photo edits (JPEG, shrinking, cropping, blur, screenshots, WebP, color changes).

| Detector | Training data |
|---|---|
| Original (`normal`) | Clean images only (my Build) |
| JPEG fix (`jpeg`) | 50% of images get a random JPEG save, quality 10 to 95 (my Build fix) |
| V2 (`mixed`) | 80% of images get 1 or 2 random edits: JPEG (quality 5 to 95), shrink (25 to 90%), random crop (keep 60 to 95%), blur (radius 0.3 to 2.0), fake screenshot (shrink 50 to 85% + border + JPEG 40 to 85) |

## How to run
1. Open `deepfake_detector_V2_iterate.ipynb` in Google Colab with a **T4 GPU** (Runtime > Change runtime type).
2. Run **Step 1** (setup + data). It downloads the dataset with `kagglehub`.
3. Run **Step 2** to train all 9 detectors (3 kinds x 3 seeds, about 15 minutes) and save them to Google Drive.
   Or skip it and run **Step 7**, which loads already-saved detectors from Drive.
4. **Step 3 / Step 7** run the tests. **Step 4** draws the charts.

## Settings
- **Data:** [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (real: NVIDIA FFHQ, fake: StyleGAN). Random subset with seed 42: 3,000 + 3,000 train, 500 + 500 validation, 1,000 + 1,000 test.
- **Model:** ResNet-18 pretrained on ImageNet, last layer replaced with 2 outputs (real / fake).
- **Training:** 3 epochs, Adam, learning rate 1e-4, batch size 64, images resized to 224x224, ImageNet normalization, random horizontal flip.
- **Seeds:** each detector trained 3 times (seeds 1, 2, 3); results are the average, with the spread between runs reported.
- **Tests (11):** clean, JPEG Q10, JPEG Q5, shrink to 25%, crop to 60%, blur radius 2, screenshot, combo (shrink 50% + crop 80% + JPEG Q30), and three edits V2 never trained on: WebP Q20, WebP Q5, color change (brightness 1.3, contrast 0.8).

## Results (saved detectors, average of 3 runs)
| | Original | JPEG fix | V2 |
|---|---|---|---|
| Clean photos | 93.2% | 94.4% | 92.1% |
| Practiced edits (7 tests) | 64.3% | 71.0% | 79.7% |
| New edits (3 tests) | 76.7% | 79.9% | 81.4% |
| Missed fakes, practiced edits | 67.1% | 50.8% | 22.1% |
| Real faces called fake, practiced edits | 4.4% | 7.3% | 18.5% |

Full per-test numbers with error bars are in the article.

## Limitations
- All real faces come from FFHQ and all fakes from StyleGAN, so the model may partly learn to tell the two datasets apart. A second dataset is needed to check.
- Only 3 runs per detector, and GPU training is not perfectly repeatable (retrained models differ by a few points).
- Edits are simulated in code, not taken from real apps.

## Credits
Method based on the baseline detectors in Rössler et al., *FaceForensics++* (ICCV 2019). Built by Akshara Abbadi for The Knowledge Society (TKS).
