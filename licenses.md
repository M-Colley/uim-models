# License audit for UI saliency and aesthetics training data

Date of access: 2026-12-12.
Method: only landing pages, READMEs, LICENSE files, repository metadata (gh API), Zenodo and DaRUS record metadata, and papers (ar5iv) were read.
No dataset archive or model weight file was downloaded and nothing was posted.
Quotes are verbatim and at most 15 words.
"none" means no quote exists.
A "no license found" statement lists the places that were checked.
Some pages could not be read directly: image-net.org (connection refused), the Reinecke data pages (404), and the FiWI page (certificate rejected; read once with certificate checking off, read-only).
Those items are marked as such.
Verdict "Overall" means use as training data for released, commercially usable weights.

## A. Interface and graphic-design saliency and importance

| Candidate | Component | Source URL | Quote | Verdict |
|---|---|---|---|---|
| UEyes (CHI 2023) | Images | https://zenodo.org/records/8010312 ; https://github.com/YueJiang-nj/UEyes-CHI2023 | "images contains all the UI screenshots used in the dataset." Record license field: "cc-by-4.0" | UNCLEAR (record is CC BY 4.0, but screenshots are third-party sites and no rights statement was found) |
| UEyes | Annotations (eye tracker logs, fixation, heat and scanpath maps) | https://zenodo.org/records/8010312 | "cc-by-4.0" (Zenodo API license id) | QUALIFIES |
| UEyes | Code (UMSI++, DeepGaze++, PathGAN++) | https://github.com/YueJiang-nj/UEyes-CHI2023 | none | UNCLEAR (no license found; checked gh license API (404), README, project page https://userinterfaces.aalto.fi/ueyeschi23) |
| UEyes | Pretrained weights | https://github.com/YueJiang-nj/UEyes-CHI2023 | none | UNCLEAR (no license found; not checked further) |
| UEyes | Overall | | | UNCLEAR (annotations are clean, image rights are the open point) |
| Imp1k (UIST 2020) | Images and annotations | http://predimportance.mit.edu/ | "Both the dataset and interface are made available." | UNCLEAR (no license found; checked project page and diviz-mit/predimportance-public README) |
| Imp1k | Code | https://github.com/diviz-mit/predimportance-public/blob/master/LICENSE | "is for non-commercial research purposes only" | DOES NOT QUALIFY |
| Imp1k | Pretrained weights (Keras h5) | https://github.com/diviz-mit/predimportance-public | none | UNCLEAR (repo LICENSE speaks of "code"; no separate weight terms) |
| Imp1k | Overall | | | UNCLEAR |
| FiWI (ECCV 2014) | Images, fixations, code | https://www-users.cse.umn.edu/~qzhao/webpage_saliency.html | none | UNCLEAR (no license found; checked the project page, which offers one 267M download) |
| FiWI | Overall | | | UNCLEAR |
| Leiva et al. mobile UI saliency (MobileHCI 2020) | Images, saliency data | https://userinterfaces.aalto.fi/mobile-saliency/ | none | UNCLEAR (no license found; page lists a 45 MB ZIP only; no repository found via GitHub search) |
| Leiva et al. | Overall | | | UNCLEAR |
| SALICON (CVPR 2015) | Annotations | https://salicon.net/challenge | "licensed under a Creative Commons Attribution 4.0 License" | QUALIFIES |
| SALICON | Images (MS COCO) | https://salicon.net/challenge | "Use of the images must abide by the Flickr Terms of Use" | UNCLEAR (third-party Flickr images, no grant) |
| MS COCO | Annotations | https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm | "licensed under a Creative Commons Attribution 4.0 License" | QUALIFIES |
| MS COCO | Images | same | "The COCO Consortium does not own the copyright of the images." | UNCLEAR |
| SALICON | Overall | | | UNCLEAR (image rights unresolved; widely used in practice, maintainer decision) |
| MASSVIS (Borkin et al.) | Images and annotations | https://github.com/massvis/dataset ; http://massvis.mit.edu/ | "No commercial use, reproduction or distribution of the images" | DOES NOT QUALIFY |
| MASSVIS | Eye-tracking data | https://github.com/massvis/eyetracking | "are for research and educational uses only" | DOES NOT QUALIFY |
| MASSVIS | Overall | | | DOES NOT QUALIFY |
| CodeCharts1K (CVPR 2020) | Images and multi-duration heatmaps | https://github.com/diviz-mit/multiduration-saliency ; http://multiduration-saliency.csail.mit.edu/ | none | UNCLEAR (no license found; checked project page, repo README, codecharts_README.md; gh license API 404) |
| CodeCharts1K | Code and MD-SEM checkpoints | https://github.com/diviz-mit/multiduration-saliency | none | UNCLEAR (no LICENSE file in repo) |
| CodeCharts1K | Overall | | | UNCLEAR |
| GDI and Bylinskii et al. importance data (UIST 2017) | Images and importance maps | http://visimportance.mit.edu/ ; http://www.dgp.toronto.edu/~donovan/layout/index.html | none | UNCLEAR (no data license found on the download page or the GDI page; images are third-party designs) |
| GDI / visimportance | Code | https://github.com/cvzoya/visimportance/blob/master/LICENSE | "is for non-commercial" and "research purposes only" (same sentence) | DOES NOT QUALIFY |
| GDI / visimportance | MASSVIS importance maps and massvis caffemodel | http://visimportance.mit.edu/ | none (derived from MASSVIS, see above) | DOES NOT QUALIFY |
| GDI / visimportance | Overall | | | DOES NOT QUALIFY for the MASSVIS part, UNCLEAR for the GDI part |
| SalChartQA (CHI 2024) | Images and saliency data | https://perceptualui.org/research/datasets/SalChartQA ; DOI 10.18419/DARUS-3884 | Project page: "The data is only to be used for non-commercial scientific purposes." DaRUS terms: "published under the Creative Commons Attribution 4.0 International (CC BY 4.0) license" | UNCLEAR (conflicting statements; the DaRUS file list is garbled, so it is not clear which files are covered) |
| SalChartQA | Code | DaRUS record terms text | "published under the GPLv3 license" | SHARE-ALIKE |
| SalChartQA | Overall | | | UNCLEAR |
| WebUI (CHI 2023) | Screenshots | https://github.com/js0nwu/webui/blob/main/COPYRIGHT.txt | "The screenshots contained in the WebUI dataset may contain copyrighted work." | UNCLEAR (custom agreement, no grant; Hugging Face tag is "other") |
| WebUI | Code | https://github.com/js0nwu/webui | none | UNCLEAR (gh license API returns NOASSERTION) |
| Rico (UIST 2017) | Screenshots and view hierarchies | https://interactionmining.org/archive/rico/copyright.txt | "The screenshots contained in the Rico dataset may contain copyrighted work." | UNCLEAR (custom agreement, no grant) |
| Rico semantic annotations | Annotations | https://github.com/google-research-datasets/rico_semantics | "CC BY-SA 4.0" | SHARE-ALIKE |

Notes for group A.
WebUI, Rico and SalChartQA are stimulus or QA sources, not saliency ground truth, except SalChartQA.
I did not read the UEyes paper for a statement on screenshot rights, so that point stays UNCLEAR.

## C. Aesthetics

| Candidate | Component | Source URL | Quote | Verdict |
|---|---|---|---|---|
| AVA (CVPR 2012) | Images (from dpchallenge.com) and ratings | https://huggingface.co/datasets/Iceclear/AVA ; https://academictorrents.com/details/71631f83b11d3d79d8f84efe0a7e12f0ac001460 | none | UNCLEAR (no license found from the authors; third-party mirrors tag Apache-2.0 or leave it empty; photographers keep copyright; the author site was not read) |
| AADB (ECCV 2016) | Images and ratings | https://github.com/aimerykong/deepImageAestheticsAnalysis | "so the dataset is for research purpose only." | DOES NOT QUALIFY |
| AADB | Models | same | "the models are for research purpose only" | DOES NOT QUALIFY |
| AADB | Code | same | none | UNCLEAR (gh license API 404; README states a patent notice) |
| Reinecke et al. CHI 2013 and CHI 2014 | Website screenshots and ratings | http://iis.seas.harvard.edu/resources/ ; https://www.eecs.harvard.edu/~kgajos/papers/2014/reinecke14visual.shtml | none | UNCLEAR (paper pages link to "Code and Data", but both data URLs return 404; no license could be read) |
| Miniukovich and De Angeli 2014 and 2015 | Ratings | https://iris.unitn.it/handle/11572/116796 | none | UNCLEAR (no public dataset found in a web search; not verified further) |
| Dou et al. Webthetics (CHI 2019 as named in the brief; IJHCS 2019 per CUHK listing) | Code and data | https://github.com/carrenD/Webthetics | "need to first download the resources released by" | UNCLEAR (code has no license (gh API 404); data is the Reinecke CHI 2014 release, whose terms are unread) |
| UICrit (UIST 2024), found additionally: 1,000 Rico screens, 3 raters each, aesthetics rating 1 to 10 | Ratings and critiques | https://github.com/google-research-datasets/uicrit | "Creative Commons Attribution 4.0 International License" | QUALIFIES |
| UICrit | Images (via Rico ids) | https://interactionmining.org/archive/rico/copyright.txt | "may contain copyrighted work" | UNCLEAR |
| Visual aesthetics of App Inventor screenshots (UFSC) | Files | https://gqs.ufsc.br/?p=1705 | none (CC BY-NC-SA 4.0 per a search summary, not read directly) | DOES NOT QUALIFY (unverified directly) |
| Mendeley web UI aesthetics set, 36 screenshots | Files | https://data.mendeley.com/datasets/t9m2z2by4c | none | UNCLEAR (license not read; too small for training) |

## D. Backbones

| Candidate | Component | Source URL | Quote | Verdict |
|---|---|---|---|---|
| torchvision | Code | https://github.com/pytorch/vision/blob/main/LICENSE | none (gh license API: BSD-3-Clause) | QUALIFIES |
| torchvision | ImageNet pretrained weights | https://github.com/pytorch/vision (README, section Pre-trained Model License) | "may have their own licenses or terms and conditions derived from the" | UNCLEAR (torchvision grants nothing and defers to the training dataset) |
| ImageNet | Images (terms of access) | https://image-net.org/accessagreement (text from a search snippet; direct fetch failed) | "Researcher shall use the Database only for non-commercial research and educational purposes." | DOES NOT QUALIFY |
| torchvision weights, overall | | | | DOES NOT QUALIFY by the ImageNet terms, with a legal gray zone for derived weights (maintainer decision) |
| DINOv2 | Code and weights | https://github.com/facebookresearch/dinov2 (README, section License) | "DINOv2 code and model weights are released under the Apache License 2.0." | QUALIFIES |
| DINOv2 | Training data LVD-142M | https://arxiv.org/abs/2304.07193 (Oquab et al. 2023, Section 3 and Table 15) | "contains ImageNet-22k, the train split of ImageNet-1k, Google Landmarks and several fine-grained datasets." | UNCLEAR (includes ImageNet-22k and the ImageNet-1k training split, plus images retrieved from 1.2 billion crawled web images; no license statement covers them) |
| DINOv2 | Optional X-ray DINO weights in the README | https://github.com/facebookresearch/dinov2 | "Model weights are released under the FAIR Noncommercial Research License." | DOES NOT QUALIFY (not needed for this project) |
| DINOv3 | Code and weights | https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md | "may only do so under the terms of this Agreement" | DOES NOT QUALIFY (custom DINOv3 License, derivatives must carry it, trade-control limits; full text not reviewed by a lawyer) |

| timm | Code | https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE | "Apache License Version 2.0, January 2004" | QUALIFIES |
| DINOv2 ViT-S/14 reg4 on Hugging Face | Weights | https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m | "license: apache-2.0" | QUALIFIES (training data: see LVD-142M above) |

The timm, Hugging Face, lightning, fsspec, imagehash, and scikit-learn rows were read on 2026-12-26.

## F. Training libraries

| Candidate | Component | Source URL | Quote | Verdict |
|---|---|---|---|---|
| lightning | Code | https://github.com/Lightning-AI/pytorch-lightning/blob/master/LICENSE | "Apache License Version 2.0, January 2004" | QUALIFIES |
| fsspec | Code | https://github.com/fsspec/filesystem_spec/blob/master/LICENSE | "BSD 3-Clause License" | QUALIFIES |
| imagehash | Code | https://github.com/JohannesBuchner/imagehash/blob/master/LICENSE | "Redistribution and use in source and binary forms, with or without modification, are permitted" | QUALIFIES (BSD-2-Clause) |
| scikit-learn | Code | https://github.com/scikit-learn/scikit-learn/blob/main/COPYING | "BSD 3-Clause License" | QUALIFIES |

## E. Evaluation library

| Candidate | Component | Source URL | Quote | Verdict |
|---|---|---|---|---|
| pysaliency | Code | https://github.com/matthias-k/pysaliency/blob/dev/LICENSE.md | "The MIT License (MIT)" | QUALIFIES |
| pysaliency | Metrics: AUC, sAUC, NSS, CC, KLD, SIM | https://github.com/matthias-k/pysaliency (README) | "Pysaliency can evaluate most commonly used saliency metrics, including AUC, sAUC, NSS, CC" | Implemented |
| pysaliency | Judd AUC, KLD, SIM in code | https://github.com/matthias-k/pysaliency/blob/dev/pysaliency/metrics.py | none (functions NSS, CC, MIT_KLDiv, SIM in metrics.py; AUC_Judd and sAUC in saliency_map_models.py) | Implemented |
| pysaliency | Maintenance | https://github.com/matthias-k/pysaliency ; https://pypi.org/project/pysaliency/ | none | Last commit on dev 2026-08-19; last PyPI release 0.2.22 on 2024-06-19; no GitHub releases; default branch is dev |

## B. Training data of related models

UMSI was pretrained on SALICON and fine-tuned on a graphic design importance set, which is either GDI or Imp1k depending on the evaluation (https://ar5iv.labs.arxiv.org/html/2008.02912).
The UMSI paper also mixes in 160 SALICON images per fine-tuning step to avoid forgetting.
The project page says UMSI is trained on posters, infographics, mobile UIs and natural images (http://predimportance.mit.edu/).
The released checkpoint file name contains "imp1k" (https://github.com/diviz-mit/predimportance-public).
MD-SEM has released checkpoints trained on CodeCharts1K and on a multi-duration SALICON variant (https://github.com/diviz-mit/multiduration-saliency).
The repository README titles the paper "How Many Glances? Modeling Multi-duration Saliency", which differs from the title given in the brief.
I did not read the multi-duration paper text itself.
Wang, Bâce and Bulling (TVCG 2023) evaluate on MASSVIS (https://ar5iv.labs.arxiv.org/html/2112.02340).
They also derive a training set called MASSVIS-MDEFD from MASSVIS.
The paper does describe a model called MD-EAM, the Multi-Duration Element Attention Model.
MD-EAM is the first stage of their full model UMSS, the Unified Model of Saliency and Scanpaths.
MD-EAM is fine-tuned on MASSVIS-MDEFD and predicts element attention maps for several durations.
Their companion data on DaRUS (DOI 10.18419/darus-3361) lists CC BY 4.0 for predictions and study results and GPLv3 for code.
Consequence: UMSS depends on MASSVIS, which does not qualify.

## Qualifying data per metric

### m9 interface saliency and importance
Fully qualifying: none.
Closest: UEyes annotations (CC BY 4.0), but the screenshot rights are unresolved.
Share-alike decision: none for saliency data (Rico semantic annotations are CC BY-SA but are not saliency labels; SalChartQA code is GPLv3).
Unclear: UEyes (images), Imp1k, FiWI, Leiva et al. mobile UI data, GDI, SalChartQA (conflicting terms).
Does not qualify: MASSVIS, Imp1k and visimportance code.
Stimulus-only sources, all unclear for image rights: Rico, WebUI.

### m30 multi-duration saliency
Fully qualifying: none.
Unclear: UEyes (1 s, 3 s, 7 s maps; annotations CC BY 4.0, image rights open), CodeCharts1K (no license found), SALICON annotations (CC BY 4.0 but Flickr image terms, and single-duration unless the multi-duration variant is used).
Share-alike decision: none.
Does not qualify: MASSVIS and the UMSS models built on it.

### m18 aesthetics
Fully qualifying: none.
Closest: UICrit ratings (CC BY 4.0), but images come from Rico, which has no grant.
Share-alike decision: none.
Unclear: AVA, Reinecke ratings, Miniukovich data, Dou et al. data.
Does not qualify: AADB (research only), UFSC App Inventor sets (CC BY-NC-SA, unverified directly).
Backbones: DINOv2 qualifies; torchvision ImageNet weights and DINOv3 do not.
