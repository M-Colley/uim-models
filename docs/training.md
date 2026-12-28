# Training on UEyes: protocol and results

This document describes how this repository trains and tests its saliency models for User Interface Metrics (UIM). The protocol was committed before the first search run. The two sections with results were added later.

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

## Results on the test images

The test images were scored once, after the chosen settings were committed. The table shows the mean CC over the 108 images with 95 % intervals. The files in `model_cards/` contain all measures and the CC of each category.

| Duration | Mean map of the category | MD-SEM | UMSI | Noise ceiling |
| --- | --- | --- | --- | --- |
| 1 s | 0.454 [0.426, 0.484] | 0.633 [0.600, 0.664] |  | 0.734 [0.704, 0.762] |
| 3 s | 0.442 [0.408, 0.476] | 0.736 [0.707, 0.761] |  | 0.837 [0.819, 0.853] |
| 7 s | 0.418 [0.387, 0.448] | 0.743 [0.719, 0.764] | 0.742 [0.718, 0.763] | 0.862 [0.849, 0.875] |

Both models meet the criterion for a candidate. The CC of MD-SEM exceeds the mean map of the category by 0.179 [0.150, 0.210] at 1 s, 0.294 [0.261, 0.329] at 3 s, and 0.325 [0.292, 0.358] at 7 s. The CC of UMSI exceeds it by 0.324 [0.293, 0.356] at 7 s. The lower limits are above zero in each of the four categories as well. The models reach 86 % to 88 % of the noise ceiling, which is the expected CC of a perfect model.

We also compared UMSI with MD-SEM at 7 s. This comparison was added after the test and is exploratory. The difference in CC (UMSI minus MD-SEM) is -0.001 [-0.010, 0.008] on the test images and 0.004 [-0.002, 0.011] on the validation images. We found no statistically significant difference. MD-SEM also predicts maps for 1 s and 3 s, so one model could replace both m9 and m30.

The comparison with m9, m30, and the ResNet-50 encoder is open, because the download of their weights is not approved yet.

## Limits of the comparison

- m9 was trained to predict which elements of a design people mark as important. m30 was trained on natural images and on information visualizations. The scores show how well their maps describe the gaze on the screenshots of UEyes.
- UEyes takes webpages and posters from Imp1k, the training data of m9. m9 may have been trained on some of the test images.
- The maps of m30 cover 0 to 0.5 s, 0.5 to 3 s, and 3 to 5 s according to its paper (Wang et al., 2023, arXiv 2112.02340). The maps of UEyes start at 0 s. The name of the weight file (`massvis_bucket_500_2000_5000`) suggests 2 s as the end of the second period. Each map of m30 is therefore also scored at every duration.
- All 18 viewers of the test images also viewed training images. The scores therefore say nothing about new viewers or other eye trackers. m9 and m30 never saw data from these viewers.
- Nine, four, or eight viewers saw each test image, depending on its block. The evaluation reports the CC that a perfect model would reach with these numbers of viewers.
- The weights are for research only until a legal check of the screenshot rights.
