# Study protocol: multi-duration attention on user interfaces with CodeCharts

Version 0.1 (draft for preregistration). Ethics approval: [ETHICS ID]. Preregistration: [PREREGISTRATION URL]. Contact: [CONTACT].

## 1. Aims and hypotheses

The study collects population-level attention maps for user interfaces after 1 s, 3 s, and 7 s of viewing. All stimuli are CC0 or CC BY. The data is released under CC BY 4.0. Saliency models for commercial use can then be trained on it.

- H1 (reliability). The corrected split-half correlation of the maps is at least 0.80 at each duration, averaged over images.
- H2 (duration). For the same image, maps of two participant groups at the same duration correlate more strongly than maps of two groups at different durations.
- H3 (validity, only with the validation arm in Section 9). CodeCharts maps of user interfaces correlate more strongly with eye-tracking maps than the mean eye-tracking map of the same category does.

## 2. Method

CodeCharts is a self-report method. A participant views an image for a fixed duration. A jittered grid of three-character codes then appears briefly. The participant types the code seen last. The position of that code is one gaze point. Rudoy et al. (2012) introduced the chart for video frames. Newman et al. (2020) describe the browser version (TurkEyes, CodeCharts section). Fosco et al. (2020) used it at 0.5 s, 3 s, and 5 s for 1,000 images (Section 3).

## 3. Viewing durations

The durations are 1 s, 3 s, and 7 s. They match the durations of the UEyes eye-tracking maps (Jiang et al., 2023). UEyes participants viewed each image for 7 s (Section 3.4), and its maps cover fixations up to 1 s, 3 s, and 7 s (Figure 4 caption).

The match has two limits. First, a CodeCharts trial yields one point per participant, and a UEyes map accumulates all fixations within the interval. Fosco et al. (2020) tested whether CodeCharts approximates the last fixation or all fixations within the viewing duration (Section 3). All fixations fit slightly better (CC 0.57 against 0.54). That test used natural images, assumed evenly spaced fixations, and covered 5 s. Second, Fosco et al. (2020) did not collect data at 7 s. The validation arm and the pilot address both limits.

## 4. Design

The design is within-subjects for duration and between-subjects for each image and duration pair. Each participant sees 90 images, each image once: 15 at 1 s, 30 at 3 s, and 45 at 7 s. The maps are less reliable at longer durations, so these get more points (Section 6). The durations are mixed at random, with 5, 10, and 15 images in each of the three parts of the session. Participants therefore cannot predict when an image ends. In blocks of equal duration, the expected end could change the viewing strategy, and H2 would confound strategy with viewing time. UEyes participants also had no cue at 1 s or 3 s, because every image stayed for 7 s (Jiang et al., 2023, Section 3.4). Lists counterbalance images over durations: set `list // 6` selects 90 images, and `list % 6` shifts the rotation of 1, 3, 3, 7, 7, and 7 s. Over the six lists of a set, each image is shown in one list at 1 s, in two lists at 3 s, and in three lists at 7 s. Each list shows all four categories at every duration. With 900 images there are 10 sets and 60 lists. The order of trials is random per participant. Participants are assigned to lists in equal numbers.

## 5. Stimuli

The target is 900 static images: 225 webpages, 225 desktop interfaces, 225 mobile interfaces, and 225 posters. Sources and license checks are listed in `stimuli/LICENSES.md`. Inclusion: CC0 or CC BY (or MIT, Apache-2.0, BSD for software that the team captures); English or language-independent text; no photograph of an identifiable person; no explicit or violent content; no third-party logo as the dominant element. At most three images come from one template or application. Each image has a record of source, author, license, and changes. Images are scaled to fit 1000 x 700 logical pixels with their aspect ratio kept.

## 6. Participants and sample size

Participants are adults (18 or older) with normal or corrected-to-normal vision who use a desktop or laptop computer. They are recruited through [RECRUITMENT PLATFORM] and paid [PAYMENT]. Each person takes part once. The target is 22, 44, and 66 valid gaze points per image at 1 s, 3 s, and 7 s. UEyes fixations predict a reliability of 0.82 at 1 s, 0.80 to 0.86 at 3 s, and 0.67 to 0.82 at 7 s (`sample_size.md`). H1 can therefore fail at 7 s. With an expected exclusion rate of 20 %, 28 sessions per list are collected, 1,680 in total. The pilot estimates the reliability at 7 s. The number of points or images is updated after the pilot and before the preregistration is submitted.

H2 is tested over 900 images. A mean difference of 0.011 in CC is detectable at a two-sided alpha of .0167 (three pairs) and a power of .90 (normal approximation). This value uses the largest standard deviation of the difference per image in UEyes, 0.092 for maps with 10 points per half. The mean differences in UEyes are 0.044 to 0.140 (`sample_size.md`).

Stopping rule: data collection ends when each list has 28 submitted sessions. No hypothesis is tested before that.

## 7. Procedure

1. Information and consent.
2. Full screen and screen check. The window must fit at least 80 % of 1000 x 700 pixels.
3. Instructions.
4. Practice: three images and one validation image with feedback. The practice repeats until the validation code is correct, at most three times. After three failures the session ends without data.
5. Three parts of 33 trials (30 images and 3 validation images) with a self-paced break before each part.
6. Demographics: age band, gender, design experience.
7. Debriefing with the participant code.

The session takes about 20 minutes (estimate; the pilot measures it).

## 8. Trial and attention checks

| Phase | Duration |
| --- | --- |
| Fixation cross at the center | 750 ms |
| Image | 1 s, 3 s, or 7 s |
| Code chart over the image area | 400 ms |
| Code entry, with the option "I did not see a code" | self-paced |

The chart duration of 400 ms follows Newman et al. (2020) (CodeCharts section, chart exposure experiment). The fixation duration follows the default of the TurkEyes CodeCharts code (MIT). Rudoy et al. (2012) used 1 s for the chart (section on chart parameters).

Phases change on animation frames. The app logs the achieved durations of fixation, image, and chart, the median and maximum frame interval, and focus loss or window resizing.

Each chart has one code per cell of about 100 x 70 pixels with random jitter. Codes are one letter and two digits from an alphabet without look-alike characters. A new chart is generated from a seed for each trial. The seed, all code positions, the response, and the image position on screen are stored.

Validation images show one simple face on a plain background at a random position for 1 s. A code within 100 pixels of the face center is correct. There are three per part. Newman et al. (2020) used photographs of faces. This study draws the face to avoid photographs of people.

## 9. Validation arm (decision of the maintainer)

No source used here validates CodeCharts against eye tracking on user interfaces. A separate list shows 40 UEyes images, 10 per category, at the three durations. These images are third-party screenshots. Their gaze points serve research only and stay outside the released training set. The eye-tracking maps are computed from the fixation positions in the logs. The recorded positions lie above the content that the viewers looked at, by 53 pixels of the UEyes screen on average. The fixations of each viewer are therefore moved by the shift in `offsets/ueyes.csv`. The shifts were estimated from the UEyes images, without CodeCharts data. The arm needs about 40 x (28 + 56 + 84) / 90 = 75 additional sessions.

## 10. Pilot

A pilot with 30 images and about 40 participants checks the session time, the exclusion rate, the share of invalid codes, the timing logs, and the reliability at 7 s. It also compares chart cells of 100 x 70 pixels with cells of 65 x 50 pixels on mobile images. A mobile image is about 320 pixels wide, so the larger cells give only three columns. Pilot data is excluded from the main dataset. Changes after the pilot are recorded in the preregistration.

## 11. Exclusion criteria (fixed before data collection)

Participant level, any of:

- more than 25 % of the validation images missed (3 or more of 9) (Fosco et al., 2020);
- reported points within 100 pixels of each other on the screen for 5 or more consecutive image trials (Fosco et al., 2020);
- more than 25 % of image trials with a nonexistent code or no code;
- more than 20 % of image trials excluded by the timing rule below;
- incomplete session.

Fosco et al. (2020) apply the first two filters (supplement, Section 1). The other three are choices of this study.

Trial level, any of: nonexistent code or no code; image or chart duration that differs from the target by more than 50 ms; focus loss or window resizing during the trial.

A script will apply the exclusions. It is written and published before data collection. Outcomes of H1 to H3 are not inspected before the exclusions are final.

## 12. Planned analysis

Maps: one point per participant and image at the code center in image coordinates, Gaussian blur with a standard deviation of 50 pixels (Fosco et al., 2020), normalized per map.

- H1: per image and duration, 10 random splits of participants into halves, Pearson correlation of the two maps, Spearman-Brown correction, mean over splits. Report the mean over images with a 95 % BCa bootstrap interval over images, per duration and category. H1 is supported at a duration if the lower bound is at least 0.80.
- H2: per image and duration pair, split-half correlation within each duration minus correlation between durations, with equal group sizes. Report the mean difference with a 95 % BCa bootstrap interval. H2 is supported for a pair if the interval lies above 0. Three pairs are tested with intervals at 98.33 %.
- H3: CC, SIM, NSS, and KLD of CodeCharts maps against UEyes maps, compared with the mean UEyes map of the category, computed without the 40 images, and with the UEyes inter-observer value. The mean map is a stricter baseline than a centered Gaussian. On the UEyes test images, it reaches a CC of 0.40 to 0.44, and the Gaussian reaches 0.12 to 0.22. Report paired differences with 95 % BCa intervals.

The same participants see all images of one set, so the errors of these images can correlate. A sensitivity analysis for H1 to H3 therefore resamples participants within lists and then images within sets. If it changes a decision, the paper reports the hypothesis as unsupported.

Exploratory: location bias per category and duration, effect of design experience.

Code: pysaliency and SciPy. Analysis code is published with the data.

## 13. Data handling

The app stores a random participant code, list, seed, answers, timings, viewport size, device pixel ratio, and demographics. It stores no name, no IP address, and no browser identification. The hosting server must not log IP addresses with the data. The recruitment platform holds its own identifiers, and the study does not link them to responses. Raw files are stored on [UNIVERSITY STORAGE] with access for the research team until [ANONYMIZATION DATE].

Participants can request deletion with their code until [WITHDRAWAL DATE]. Anonymization then replaces the codes with new random identifiers, removes the seed where it equals the code, and drops demographics from the public trial data. Demographics are released as aggregated counts.

## 14. Release

The anonymized gaze points, trial data, maps, validation results, and exclusion script are released on [REPOSITORY, DOI] under CC BY 4.0. Each stimulus keeps its own license and attribution. The app is MIT licensed. The preregistration and this protocol are public.

## References

- Camilo Fosco, Anelise Newman, Pat Sukhum, Yun Bin Zhang, Nanxuan Zhao, Aude Oliva, and Zoya Bylinskii. 2020. How much time do you have? Modeling multi-duration saliency. CVPR 2020.
- Yue Jiang, Luis A. Leiva, Hamed Rezazadegan Tavakoli, Paul R. B. Houssel, Julia Kylmälä, and Antti Oulasvirta. 2023. UEyes: Understanding visual saliency across user interface types. CHI 2023. https://doi.org/10.1145/3544548.3581096
- Anelise Newman, Barry McNamara, Camilo Fosco, Yun Bin Zhang, Pat Sukhum, Matthew Tancik, Nam Wook Kim, and Zoya Bylinskii. 2020. TurkEyes: A web-based toolbox for crowdsourcing attention data. CHI 2020. arXiv:2001.04461.
- Dmitry Rudoy, Dan B. Goldman, Eli Shechtman, and Lihi Zelnik-Manor. 2012. Crowdsourcing gaze data collection. Collective Intelligence 2012. arXiv:1204.3367.
