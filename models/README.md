# Model checkpoints

The app loads any of these ResNet-18 checkpoints saved by the notebook:

| File | Model |
|---|---|
| `phase2_r1.pt` | Phase 2 student (best single model) |
| `teacher_rot.pt` | Rotation-robust teacher |
| `phase1_best.pt` | Phase 1 model (labelled data only) |

One file is enough to run the app. With all three, the app can average them (the final 86.31% setup).
