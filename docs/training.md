# Training on UEyes: protocol

This protocol describes how this repository trains and tests its saliency models for User Interface Metrics (UIM). It was committed before the first search run.

## Models

| Configuration | Model | Encoder | Predicted maps | Purpose |
| --- | --- | --- | --- | --- |
| `umsi_dinov2` | UMSI | DINOv2 ViT-S/14, frozen | 7 s | candidate to replace m9 |
| `mdsem_dinov2` | MD-SEM | DINOv2 ViT-S/14, frozen | 1 s, 3 s, and 7 s | candidate to replace m30 |
| `umsi_resnet50` | UMSI | ResNet-50 with ImageNet weights, frozen | 7 s | comparison for research |

`src/uim_models/models.py` and `src/uim_models/training.py` list the deviations from the papers.

## Training

A run trains for 10 epochs on the 1,642 training images of `splits/ueyes.csv`. The learning rate follows a cosine from its start value to zero. After each epoch, the model predicts the 183 validation images. Its score is the correlation coefficient (CC) between predicted map and gaze map, averaged over images and durations. The run keeps the weights of the epoch with the highest CC. Each configuration is trained with three seeds.

One pilot run per model determined the number of epochs. Both runs used seed 0, a learning rate of 0.0003, and a weight of 1 for the normalized scanpath saliency (NSS) in the loss of MD-SEM. The table shows that both models overfit after a few epochs: the training CC keeps rising while the validation CC falls. The pilot runs are not part of the results.

| Model | Epochs of the pilot | Best epoch | CC in the best epoch (training, validation) | CC in the last epoch (training, validation) |
| --- | --- | --- | --- | --- |
| UMSI | 30 | 6 | 0.848, 0.764 | 0.969, 0.735 |
| MD-SEM | 20 | 5 | 0.774, 0.714 | 0.918, 0.667 |

## Choice of settings

`scripts/train.py --search` trains every combination of these values with all three seeds.

| Setting | Values | Models |
| --- | --- | --- |
| Learning rate | 0.0001, 0.0003, 0.001 | all |
| NSS weight | 1 and 10, the two values of the MD-SEM paper | MD-SEM |

The combination with the highest mean validation CC is chosen. If the best learning rate is the smallest or largest value, the range is extended by one step in this direction until the best value lies inside it. CC is the criterion because the loss itself changes with the NSS weight.

### Result

This result was committed before the first test image was scored.

| Model | Learning rate | NSS weight | Mean validation CC | CC with seeds 1, 2, and 3 | Chosen |
| --- | --- | --- | --- | --- | --- |
| UMSI | 0.0001 |  | 0.7557 | 0.7547, 0.7533, 0.7591 |  |
| UMSI | 0.0003 |  | 0.7625 | 0.7607, 0.7624, 0.7644 | yes |
| UMSI | 0.001 |  | 0.7622 | 0.7628, 0.7635, 0.7603 |  |
| MD-SEM | 0.0001 | 1 | 0.7126 | 0.7153, 0.7116, 0.7110 |  |
| MD-SEM | 0.0001 | 10 | 0.7036 | 0.7016, 0.7043, 0.7047 |  |
| MD-SEM | 0.0003 | 1 | 0.7197 | 0.7188, 0.7195, 0.7207 | yes |
| MD-SEM | 0.0003 | 10 | 0.7099 | 0.7063, 0.7103, 0.7131 |  |
| MD-SEM | 0.001 | 1 | 0.7143 | 0.7141, 0.7128, 0.7158 |  |
| MD-SEM | 0.001 | 10 | 0.7111 | 0.7093, 0.7125, 0.7114 |  |

Both models reached the highest mean CC with a learning rate of 0.0003. This value lies inside the range, so the range was not extended. MD-SEM scored lower with an NSS weight of 10 than with a weight of 1 at every learning rate. The learning rates 0.0003 and 0.001 of UMSI differ by 0.0003 in CC, which is less than the variation between seeds. The runs with the chosen settings are the final models and are not trained again.

## Test

The 108 test images are scored after all settings are chosen. The scores of an image are averaged over the seeds. Differences between two models are paired by image and get 95 % BCa bootstrap intervals over images. CC is the primary measure. We also report the Kullback-Leibler divergence (KLD), NSS, similarity (SIM), and two variants of the area under the curve (AUC): AUC-Judd and shuffled AUC.

A model becomes a candidate for UIM if its CC exceeds the mean map of the category at every duration that it predicts. The lower limit of the interval of the difference must be above zero. The mean map uses the category of a test image and ignores its content. The maintainer decides on the integration.

UIM contains the original models. m9 predicts one map, which is scored at all three durations. m30 predicts maps for 0.5 s, 3 s, and 5 s, and only its 3 s map has a counterpart in UEyes.

## Limits of the comparison

- UEyes takes webpages and posters from Imp1k, the training data of m9. m9 may have been trained on some of the test images.
- All 18 viewers of the test images also viewed training images. The scores therefore say nothing about new viewers or other eye trackers. m9 and m30 never saw data from these viewers.
- Nine, four, or eight viewers saw each test image, depending on its block. The evaluation reports the CC that a perfect model would reach with these numbers of viewers.
- The weights are for research only until a legal check of the screenshot rights.
