# Datasheet (draft)

Questions from Gebru et al., Datasheets for datasets, Communications of the ACM 64(12), 2021 (arXiv:1803.09010). Placeholders mark answers that the protocol does not fix.

## Motivation

- Purpose, task, and gap: train and evaluate multi-duration saliency models for user interfaces that may be used commercially. The license audit (`licenses.md`) found no interface dataset that fully qualifies.
- Creator: [TEAM], [UNIVERSITY].
- Funding: [FUNDER].
- Other comments: none.

## Composition

- Instances: gaze points reported for an image at one duration; images of webpages, desktop interfaces, mobile interfaces, and posters; maps per image and duration.
- Number: planned 900 images, about 22, 44, and 66 valid points per image at 1 s, 3 s, and 7 s, about 119,000 valid points.
- Sample: images are a purposive selection of openly licensed material. They do not represent all interfaces. Templates and open source software are overrepresented.
- Data per instance: image identifier, duration, code chart, response, gaze coordinates, timings. Raw images with license and attribution.
- Label: the gaze point.
- Missing information: points removed by the exclusion criteria.
- Relationships: points link to an image, a duration, and an anonymous participant identifier.
- Splits: [SPLITS], by image and grouped by template or application.
- Errors and noise: self-report error, chart resolution of about 100 x 70 pixels, uncontrolled viewing distance and display, browser timing.
- Self-contained: yes. Source URLs are recorded and may change.
- Confidential data: none.
- Offensive content: screened out by the inclusion criteria.
- Subpopulations: demographics are released only as totals.
- Identification of individuals: not intended to be possible after anonymization.
- Sensitive data: none collected.

## Collection process

- Acquisition: self-report with CodeCharts in a browser. See `protocol.md`.
- Reported or observed: reported by participants; timings observed by the app.
- Mechanisms and validation: validation images, exclusion criteria, unit tests of chart generation and mapping. Validation against eye tracking only if the validation arm runs.
- Sampling strategy: counterbalanced lists over a fixed image set.
- Personnel and pay: [TEAM]; participants paid [PAYMENT].
- Timeframe: [START] to [END]. The images were created earlier by others.
- Ethics review: [ETHICS ID].
- Source: directly from participants through [RECRUITMENT PLATFORM].
- Notification and consent: information sheet and consent form, including release under CC BY 4.0.
- Revocation: by participant code until [WITHDRAWAL DATE].
- Impact analysis: [DPIA STATUS].
- Other comments: none.

## Preprocessing, cleaning, labeling

- Processing: exclusions, Gaussian blur (50 px), anonymization.
- Raw data: the anonymized raw trial data is released with the maps.
- Software: released under MIT with the data.

## Uses

- Used already: no.
- Repository of papers: [PAPER LIST].
- Other tasks: study of attention over time, location bias, design evaluation.
- Impact on future uses: the maps describe participants of [RECRUITMENT PLATFORM] viewing English or language-independent interfaces on desktop screens, including mobile interfaces shown on a desktop.
- Mitigation: report participant totals and the display setup.
- Unsuitable tasks: inferring attention of individuals, clinical use, claims about mobile devices in hand.

## Distribution

- Third parties: public.
- Method: [REPOSITORY].
- DOI: [DOI].
- When: [DATE], after the withdrawal date.
- License: gaze data CC BY 4.0; each image keeps its own license (`stimuli/LICENSES.md`).
- Third-party restrictions: trademarks in images are not licensed.
- Export controls: none known.

## Maintenance

- Host and maintainer: [MAINTAINER] on [REPOSITORY].
- Contact: [CONTACT].
- Erratum: [ERRATUM PAGE].
- Updates: versioned releases; removal of images on justified rights claims.
- Retention: identifiable raw data until [ANONYMIZATION DATE]; anonymized data without limit.
- Older versions: stay available with a change log, except images removed for rights reasons.
- Contributions: issues and pull requests on [REPOSITORY]; maintainers verify licenses and data quality and announce changes in the change log.
