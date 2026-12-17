# Semi-Supervised Animal Classification under Domain Shift (ResNet-18)

Classifying 10 animal classes with only 779 labelled images, then improving the model with
14,800 unlabelled images using Noisy Student self-training. Built for a campus ML assessment,
with the restriction of using only ResNet-18.

## The problem
- 10 classes (Animals-10, Italian class names: cane = dog, gatto = cat, ragno = spider, etc.)
- 779 labelled images, 14,800 unlabelled images, 10,477 test images
- Phase 1: train on labelled data only
- Phase 2: use the unlabelled data as well

## Key finding: domain shift
Pseudo-labelling initially made the model worse. Investigating why showed that the
labelled images were **greyscale and upright**, while the unlabelled and test images
were **colour and rotated by 90°/180°/270°**.

Evidence:
- Model confidence was 0.74 on validation images but only 0.27 on unlabelled images
- The model labelled 6,033 of 14,800 unlabelled images as "cat"
- On rotated images, the Phase 1 model dropped from 90% to 65% accuracy

Fix:
- Convert all images to greyscale
- Train with random 90° rotations
- Average predictions over 4 orientations (× horizontal flip) at test time
- Select models on a rotated validation set that mirrors the test conditions

## Approach
**Phase 1:** ImageNet-pretrained ResNet-18, full fine-tuning, AdamW with one-cycle learning rate,
label smoothing, mixed precision, class-balanced sampling. Models selected by mean per-class accuracy.

**Phase 2 (Noisy Student):**
1. Train a rotation-robust teacher on the labelled images
2. Teacher pseudo-labels the 14,800 unlabelled images
3. Keep the most confident half of each predicted class (max 500) → 4,893 balanced pseudo-labels
4. Train a fresh student on labelled + pseudo-labelled images with RandAugment
5. Final prediction averages the student, teacher and Phase 1 model at 256×256 input

## Results
| Submission | Test accuracy |
|---|---|
| Phase 1 (labelled data only) | 80.46% |
| Phase 2 (labelled + unlabelled, 3 ResNet-18s averaged) | **86.31%** |

The student beat the teacher by about 4 points of mean per-class accuracy, and the rotated
validation set predicted test accuracy within 1–2 points.

## Experiment log
| Step | Change | Effect |
|---|---|---|
| Phase 1 baseline | Pretrained ResNet-18 | 88.5% val, but cat class only 60% |
| Class balancing | Balanced sampling, 30 epochs | Mean per-class 84.6% → 88.4% |
| Pseudo-labels, global threshold | Single confidence cut-off | 600 spiders, 0 squirrels; worse |
| Pseudo-labels, per-class selection | Top half per class | Still worse → led to finding the domain shift |
| Domain-shift fix | Greyscale + rotation training + rotated validation | Student +4 points over teacher |
| Ensemble + 256 px input | Average 3 models | Test 84.16% → 86.31% |

## Demo app (Streamlit)
A local web app for trying the trained model: upload a photo (or use your webcam) and it
predicts the animal, with confidence, top-3 guesses, a chart of all classes, and a
**rotation test** that shows the photo at 0°/90°/180°/270° with a prediction for each.

![Animal classifier app: an elephant photo predicted as elephant with 83.9% confidence](docs/demo.png)

**Rotation test:** the same photo at all four orientations gets the same prediction,
thanks to rotation-robust training and rotation averaging.

![Rotation test: elephant predicted at 84% at 0°, 90°, 180° and 270°](docs/rotation.png)

<details>
<summary>Probabilities for all 10 classes</summary>

![Bar chart of class probabilities](docs/all_classes.png)

</details>

<sub>Demo photo from Unsplash.</sub>

### Run it
Requires Python 3.10 or newer. In a terminal:

```
git clone https://github.com/sathyapv14/semi_supervised_classification.git
cd semi_supervised_classification
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
On macOS / Linux, activate with `source .venv/bin/activate` instead.

The app opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it.
The first install downloads about 300 MB (mostly PyTorch); after that it runs offline.

The trained checkpoint `models/phase2_r1.pt` is included. To use the full 3-model ensemble,
add `teacher_rot.pt` and `phase1_best.pt` to `models/` (see [models/README.md](models/README.md)).

### Project structure
```
├── semi_supervised_resnet18.ipynb   training notebook (Colab)
├── app.py                           Streamlit app
├── src/
│   ├── model.py                     builds ResNet-18 and loads checkpoints
│   └── predict.py                   greyscale preprocessing + rotation-averaged prediction
├── models/                          trained checkpoints (.pt)
├── .streamlit/config.toml           app theme
├── docs/                            screenshots for this README
└── requirements.txt
```

## Training notebook
Open `semi_supervised_resnet18.ipynb` in Google Colab with a T4 GPU. The dataset was provided
for the assessment and is not included in this repository.

## Tech stack
Python, PyTorch, torchvision, scikit-learn, pandas, Streamlit, Google Colab (T4 GPU)

## Next steps
- FixMatch-style consistency training
- Rotation prediction as a self-supervised pretraining task
