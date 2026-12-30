# Stimulus sources

Accessed 2026-12-26. Only web pages, repository metadata, and search API counts were read. No stimulus was downloaded. Quotes have at most 15 words. "Estimate" is the number of images expected after screening. It is a planning guess from template, file, and repository counts and was not verified by screening. The license check of each selected file is still required.

## Candidates

| Source | URL | License quote | Verdict | Webpage | Desktop | Mobile | Poster |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Figma Community, free design files | https://help.figma.com/hc/en-us/articles/360042296374 | "Free files are published under an Attribution 4.0 International (CC BY 4.0) license." | Qualifies per file, with checks | 100 | 50 | 200 | 50 |
| HTML5 UP templates (44 on the home page) | https://html5up.net/license | "licensed under the Creative Commons Attribution 3.0 License" | Qualifies; replace images | 100 | 0 | 40 | 0 |
| Start Bootstrap templates (40 MIT repositories) | https://github.com/StartBootstrap | "released under the MIT license" | Qualifies; check images | 100 | 0 | 40 | 0 |
| Wikimedia Commons screenshots | https://commons.wikimedia.org/wiki/Commons:Screenshots | "all content in them is under a free license or in the public domain" | Qualifies per file for CC0 and CC BY only | 30 | 150 | 20 | 0 |
| Own captures of MIT, BSD, Apache-2.0 applications | repositories below | "to use, copy, modify, merge, publish, distribute" (MIT) | Qualifies; remove trademarks | 80 | 200 | 150 | 0 |
| Zenodo posters under CC BY 4.0 | https://zenodo.org/search?q=&f=resource_type%3Aposter | "for any purpose, even commercially" (CC BY 4.0 deed) | Qualifies per record, with checks | 0 | 0 | 0 | 300 |
| Rijksmuseum posters marked CC0 | https://data.rijksmuseum.nl/policy/information-and-data-policy | "Creative Commons Zero 1.0 (CC0 1.0) Public Domain Dedication" | Qualifies for CC0 items; historical style | 0 | 0 | 0 | 80 |
| Openverse search (CC0, CC BY) | https://docs.openverse.org/terms_of_service.html | "does not verify its data whatsoever" | Search aid only; verify at the origin | 0 | 0 | 0 | 50 |

## Findings per source

- Figma. The help center states CC BY 4.0 for free files and slide templates. The page https://www.figma.com/legal/community-free-resource-license/ is restrictive ("non-sublicensable right"). The help center assigns it to free plugins and widgets. The Community terms (updated 2025-06-18) state that the license is agreed with the creator, and a text search found no CC BY statement in them. Creators may add license types. Record the help page and the file page with date for each file. The acceptable use policy on automated collection was not read, so export files by hand. Ask a legal adviser to confirm the file license before release.
- HTML5 UP and Start Bootstrap. The template license does not cover demo photographs. Replace every photograph with a CC0 image. The license of the HTML5 UP demo images was not verified (unsplash.com/license returned HTTP 401). Give attribution for HTML5 UP.
- Wikimedia Commons. A search on 2026-12-26 counted 97,622 files under "Screenshots of free software" (with subcategories), 3,905 tagged CC0 and 986 tagged CC BY 4.0. Older CC BY versions were not counted. Many files show GPL software or are CC BY-SA, which does not qualify. Accept a CC0 or CC BY tag only if the shown software and content allow it.
- Own captures. Licenses checked through the GitHub API: microsoft/vscode (MIT, build from source; the branded Visual Studio Code product has other terms), excalidraw/excalidraw (MIT), microsoft/terminal (MIT), files-community/Files (MIT), devtoys-app/DevToys (MIT), ColorlibHQ/AdminLTE (MIT), tabler/tabler (MIT), home-assistant/frontend (Apache-2.0), android/nowinandroid (Apache-2.0), flutter/gallery (BSD-3-Clause). Desktop and mobile estimates need about 30 to 50 applications, so more must be selected. Capture with our own or CC0 demo content.
- Zenodo. The API counted 40,862 poster records under CC BY 4.0. Posters often contain third-party figures and logos that the depositor cannot license. Screen each poster. Scientific posters differ from the advertisement and infographic posters of UEyes.
- Rijksmuseum. Use items marked CC0 only. The Public Domain Mark is a different status. The Met Museum policy page could not be read.

## Excluded

- CC BY-SA, GPL, and AGPL material: share-alike (decision D2). Examples: obsproject/obs-studio, streetcomplete/StreetComplete, drawdb-io/drawdb.
- Screenshots of live websites, Rico, UEyes images: no grant for the content.

## Recurring problems

- Logos and trademarks. CC BY 4.0: "Patent and trademark rights are not licensed under this Public License." Remove or replace logos and product names that dominate an image.
- Fonts. A rendered screenshot contains glyphs and no font file. Check the license of fonts and icon sets in each template.
- Embedded photographs and artwork carry their own rights. Replace them with CC0 images.
- Persons. Exclude photographs of identifiable people.
- Attribution. Publish title, author, URL, license, and changes per image with the dataset.

## Recommended mix (225 images per category)

| Category | Mix |
| --- | --- |
| Webpage | 80 HTML5 UP, 80 Start Bootstrap, 45 Figma, 20 own captures of web applications |
| Desktop | 130 own captures, 70 Commons, 25 Figma |
| Mobile | 100 own captures, 100 Figma, 25 responsive template views |
| Poster | 130 Zenodo, 45 Rijksmuseum, 50 Figma |

At most three images per template or application limit near duplicates. Templates then yield about 250 webpage images (84 templates, three views each). Desktop and mobile are the hardest categories.
