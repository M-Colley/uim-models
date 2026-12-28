# Training on UEyes: protocol and results

This document describes how this repository trains and tests its saliency models for User Interface Metrics (UIM). The protocol was committed before the first search run. The sections with results were added later.

## Two rounds

The first round trained and tested the models on the recorded gaze positions of UEyes. We then compared the original models m9 and m30 with the gaze maps of the test images. The maps of both models fitted better after we moved them up by 3 % of the longer side of the screenshot. We therefore checked the gaze positions on the training images. The recorded positions lie above the content that the viewers looked at, by 53 screen pixels on average. `docs/ueyes.md` describes this offset and its correction.

The second round uses the corrected positions. It repeats the search, the training, and the test with the protocol below. The test images are therefore scored twice, and the decision to correct the positions was made after the first test. The estimate of the offsets uses the training images and no model prediction. The paragraphs above and the list of comparisons in [Test](#test) were committed before the first run of the second round.

The first search of the second round revealed an error in the loss of UMSI. Two of the twelve UMSI runs that it started stopped, both with a learning rate of 0.001 and seed 2. The code computed the cross entropy of the classes from probabilities in 32 bits. When the model was almost certain of a wrong class, the probability of this class was rounded to 1. The gradient was then up to 17,500 times too large. In both runs, the first such step ruined the model, and the gradient became undefined 73 and 63 batches later. `uim_models.losses` now computes the cross entropy from the logits, which gives the exact gradient. The loss was corrected before any trained model of the second round was tested. All UMSI runs of the second round were repeated with the corrected loss. MD-SEM predicts no class, so the runs of its search were kept. The three MD-SEM runs with the chosen settings were repeated with the corrected code. Their weights and validation scores are identical to those of the first runs, bit for bit. The UMSI runs of the first round used the incorrect loss.

## Models

| Configuration | Model | Encoder | Predicted maps | Purpose |
| --- | --- | --- | --- | --- |
| `umsi_dinov2` | UMSI | DINOv2 ViT-S/14, frozen | 7 s | candidate to replace m9 |
| `mdsem_dinov2` | MD-SEM | DINOv2 ViT-S/14, frozen | 1 s, 3 s, and 7 s | candidate to replace m30 |
| `umsi_resnet50` | UMSI | ResNet-50 with ImageNet weights, frozen | 7 s | comparison for research |

`src/uim_models/models.py` and `src/uim_models/training.py` list the deviations from the papers.

## Training

A run trains for 10 epochs on the 1,642 training images of `splits/ueyes.csv`. The learning rate follows a cosine from its start value to zero. After each epoch, the model predicts the 183 validation images. Its score is the correlation coefficient (CC) between predicted map and gaze map, averaged over images and durations. The run keeps the weights of the epoch with the highest CC. Each configuration is trained with three seeds.

One pilot run per model determined the number of epochs. Both runs used seed 0, a learning rate of 0.0003, and a weight of 1 for the normalized scanpath saliency (NSS) in the loss of MD-SEM. The table shows that both models overfit after a few epochs: the training CC keeps rising while the validation CC falls. The pilot runs used the recorded gaze positions. They are not part of the results. Both rounds use 10 epochs.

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

## Test

The 108 test images are scored after all settings are chosen. The scores of an image are averaged over the seeds. Differences between two models are paired by image and get 95 % BCa bootstrap intervals over images. CC is the primary measure. We also report the Kullback-Leibler divergence (KLD), NSS, similarity (SIM), and two variants of the area under the curve (AUC): AUC-Judd and shuffled AUC.

A model becomes a candidate for UIM if its CC exceeds the mean map of the category at every duration that it predicts. The lower limit of the interval of the difference must be above zero. The mean map uses the category of a test image and ignores its content. The maintainer decides on the integration.

UIM contains the original models. m9 predicts one map, which is scored at all three durations. m30 predicts maps for 0.5 s, 3 s, and 5 s, and only its 3 s map has a counterpart in UEyes.

The second round compares these models:

1. UMSI and MD-SEM with the mean map of the category, at every duration that they predict. This is the criterion above.
2. UMSI and MD-SEM with m9, at every duration that they predict.
3. MD-SEM with the 3 s map of m30 at 3 s. The other maps and durations of m30 are exploratory.
4. UMSI with DINOv2 and UMSI with ResNet-50 at 7 s.
5. UMSI with MD-SEM at 7 s. In the first round, this comparison was added after the test.

## First round: recorded positions

The search chose a learning rate of 0.0003 for both models and an NSS weight of 1 for MD-SEM. The table shows the mean CC on the test images with 95 % intervals. m9 and m30 were scored after the other models. [The version of this document from the first round](https://github.com/M-Colley/uim-models/blob/81429dd842d9a7b87e5412a2ee285c3a1f5848c7/docs/training.md) contains the scores of the search and the differences between the models.

| Duration | Mean map of the category | m9 | m30, 3 s map | MD-SEM | UMSI | Noise ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| 1 s | 0.454 [0.426, 0.484] | 0.263 [0.240, 0.286] | 0.288 [0.258, 0.321] | 0.633 [0.600, 0.664] |  | 0.734 [0.704, 0.762] |
| 3 s | 0.442 [0.408, 0.476] | 0.376 [0.348, 0.404] | 0.417 [0.390, 0.446] | 0.736 [0.707, 0.761] |  | 0.837 [0.819, 0.853] |
| 7 s | 0.418 [0.387, 0.448] | 0.404 [0.376, 0.431] | 0.420 [0.394, 0.447] | 0.743 [0.719, 0.764] | 0.742 [0.718, 0.763] | 0.862 [0.849, 0.875] |

The models of the first round learned the offset of the recorded positions. Their maps therefore lie too high on the screenshot. The second round replaces them.

## Second round: corrected positions

### Search

The table shows the CC on the validation images. The search chose a learning rate of 0.0003 for every model and an NSS weight of 1 for MD-SEM. This learning rate lies inside the tested range, so the range was not extended. These scores and the chosen values were committed before the trained models were tested.

| Model | Learning rate | NSS weight | Mean validation CC | CC with seeds 1, 2, and 3 | Chosen |
| --- | --- | --- | --- | --- | --- |
| UMSI, DINOv2 | 0.0001 |  | 0.7664 | 0.7631, 0.7649, 0.7712 |  |
| UMSI, DINOv2 | 0.0003 |  | 0.7720 | 0.7719, 0.7714, 0.7725 | yes |
| UMSI, DINOv2 | 0.001 |  | 0.7712 | 0.7718, 0.7721, 0.7697 |  |
| UMSI, ResNet-50 | 0.0001 |  | 0.6744 | 0.6704, 0.6791, 0.6736 |  |
| UMSI, ResNet-50 | 0.0003 |  | 0.6781 | 0.6771, 0.6802, 0.6770 | yes |
| UMSI, ResNet-50 | 0.001 |  | 0.6711 | 0.6673, 0.6752, 0.6709 |  |
| MD-SEM, DINOv2 | 0.0001 | 1 | 0.7248 | 0.7247, 0.7243, 0.7254 |  |
| MD-SEM, DINOv2 | 0.0001 | 10 | 0.7137 | 0.7104, 0.7147, 0.7161 |  |
| MD-SEM, DINOv2 | 0.0003 | 1 | 0.7293 | 0.7268, 0.7314, 0.7296 | yes |
| MD-SEM, DINOv2 | 0.0003 | 10 | 0.7153 | 0.7126, 0.7129, 0.7203 |  |
| MD-SEM, DINOv2 | 0.001 | 1 | 0.7271 | 0.7258, 0.7265, 0.7291 |  |
| MD-SEM, DINOv2 | 0.001 | 10 | 0.7187 | 0.7160, 0.7201, 0.7202 |  |

### Test

UMSI and MD-SEM exceed the mean map of the category at every duration that they predict. Both therefore meet the criterion for a candidate. The table shows the mean CC on the test images with 95 % intervals.

<!-- table: durations category_mean m9 m9_adapted m30_3s m30_3s_adapted umsi_resnet50 mdsem_dinov2 umsi_dinov2 noise_ceiling -->

| Map | 1 s | 3 s | 7 s |
| --- | --- | --- | --- |
| mean map of the category | 0.438 [0.409, 0.467] | 0.421 [0.386, 0.457] | 0.396 [0.364, 0.428] |
| m9 | 0.335 [0.312, 0.358] | 0.431 [0.403, 0.458] | 0.447 [0.418, 0.474] |
| m9, adapted | 0.528 [0.499, 0.557] | 0.557 [0.521, 0.590] | 0.518 [0.485, 0.549] |
| m30, 3 s map | 0.338 [0.309, 0.368] | 0.465 [0.434, 0.496] | 0.465 [0.435, 0.495] |
| m30, 3 s map, adapted | 0.532 [0.503, 0.562] | 0.570 [0.538, 0.602] | 0.548 [0.520, 0.575] |
| `umsi_resnet50` |  |  | 0.647 [0.618, 0.674] |
| `mdsem_dinov2` | 0.629 [0.595, 0.659] | 0.733 [0.705, 0.758] | 0.739 [0.715, 0.759] |
| `umsi_dinov2` |  |  | 0.740 [0.716, 0.761] |
| noise ceiling | 0.756 [0.730, 0.778] | 0.843 [0.826, 0.859] | 0.865 [0.851, 0.877] |

m9 and m30 were trained on other data. Part of their distance to the new models therefore comes from general properties of UEyes, such as the blur of the gaze maps and the typical gaze position in each category. After the test, we added adapted versions of both maps to measure this part. `scripts/adapt_maps.py` blurs a map, applies a power function, and multiplies the result by a power of the mean map of the category. For each duration, it chooses the settings with the highest CC on the validation images. We adapted all three maps of m30. The adapted 3 s map has the highest validation CC at every duration, so the tables contain only this one.

The next table shows the paired differences in CC. The first seven rows follow the order of the planned comparisons. The other rows are exploratory, and so are the comparisons with the 3 s map of m30 at 1 s and 7 s.

<!-- table: durations umsi_dinov2:category_mean mdsem_dinov2:category_mean umsi_dinov2:m9 mdsem_dinov2:m9 mdsem_dinov2:m30_3s umsi_dinov2:umsi_resnet50 umsi_dinov2:mdsem_dinov2 umsi_dinov2:m9_adapted mdsem_dinov2:m9_adapted mdsem_dinov2:m30_3s_adapted -->

| Map | 1 s | 3 s | 7 s |
| --- | --- | --- | --- |
| `umsi_dinov2` minus mean map of the category |  |  | 0.344 [0.311, 0.376] |
| `mdsem_dinov2` minus mean map of the category | 0.191 [0.160, 0.222] | 0.312 [0.279, 0.348] | 0.342 [0.308, 0.377] |
| `umsi_dinov2` minus m9 |  |  | 0.293 [0.266, 0.320] |
| `mdsem_dinov2` minus m9 | 0.293 [0.259, 0.326] | 0.302 [0.269, 0.333] | 0.291 [0.266, 0.319] |
| `mdsem_dinov2` minus m30, 3 s map | 0.291 [0.257, 0.324] | 0.268 [0.237, 0.299] | 0.274 [0.248, 0.303] |
| `umsi_dinov2` minus `umsi_resnet50` |  |  | 0.093 [0.077, 0.111] |
| `umsi_dinov2` minus `mdsem_dinov2` |  |  | 0.001 [-0.008, 0.010] |
| `umsi_dinov2` minus m9, adapted |  |  | 0.222 [0.193, 0.252] |
| `mdsem_dinov2` minus m9, adapted | 0.101 [0.069, 0.130] | 0.176 [0.143, 0.210] | 0.220 [0.193, 0.251] |
| `mdsem_dinov2` minus m30, 3 s map, adapted | 0.097 [0.067, 0.128] | 0.163 [0.132, 0.194] | 0.190 [0.166, 0.216] |

- **Original models:** UMSI and MD-SEM exceed m9, and MD-SEM exceeds the 3 s map of m30. The adaptation removes about two thirds of these differences at 1 s, 40 % at 3 s, and 24 % to 31 % at 7 s. The new models still exceed the adapted maps at every duration.
- **Encoder:** `umsi_dinov2` has a higher CC than `umsi_resnet50`.
- **UMSI and MD-SEM:** we found no statistically significant difference in CC at 7 s.
- **Other measures and categories:** in the first four comparisons, the first model is better in all six measures. Its CC is also higher in each of the four categories. All these intervals exclude zero. The same holds for the comparisons with the adapted maps, with one exception: for posters at 1 s, MD-SEM shows no statistically significant difference in CC to either adapted map.

The predictions of m9 and m30 are the same in both rounds, and only the gaze maps changed. The CC of m9 and of the 3 s map of m30 rises by 0.04 to 0.07. The CC of the retrained models changes by less than 0.005.

The [model cards](../model_cards) contain all measures and categories. `scores/ueyes_test.csv` contains the scores of every test image. `scripts/compare.py` computes the means, intervals, and differences from this file. The scored UMSI runs were trained with commit `6eed231`, and the scored MD-SEM runs with commit `98fa6e0`.

## Limits of the comparison

- Only the new models were trained on UEyes. The adaptation changes the maps of m9 and m30, and their networks keep the original weights. A test on a second dataset is missing.
- m9 was trained to predict which elements of a design people mark as important. m30 was trained on natural images and on information visualizations. The scores show how well their maps describe the gaze on the screenshots of UEyes.
- UEyes takes webpages and posters from Imp1k, the training data of m9. m9 may have been trained on some of the test images.
- The maps of m30 cover 0 to 0.5 s, 0.5 to 3 s, and 3 to 5 s according to its paper (Wang et al., 2023, arXiv 2112.02340). The maps of UEyes start at 0 s. The name of the weight file (`massvis_bucket_500_2000_5000`) suggests 2 s as the end of the second period. Each map of m30 is therefore also scored at every duration.
- All 18 viewers of the test images also viewed training images. The scores therefore say nothing about new viewers or other eye trackers. The intervals describe new screenshots for the same viewers. They do not contain the uncertainty from the choice of viewers.
- Up to nine, four, or eight viewers saw each test image, depending on its block. The evaluation reports the CC that a perfect model would reach with these numbers of viewers.
- The comparison of the encoders holds for the settings of this protocol. The number of epochs comes from pilot runs with DINOv2. With ResNet-50, the validation CC is highest after the first or second epoch in all nine runs. The trained part is also larger with ResNet-50 (23.8 million weights) than with DINOv2 (8.0 million weights).
- The weights are for research only until a legal check of the screenshot rights.
