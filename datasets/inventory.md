# Multilingual data inventory

Local snapshot prepared December 2, 2026. Counts are bilingual sentence-pair records in stored order. The bidirectional manifests allow either side to be the model input. Each row in the language table contributes to both of its languages. The pair table counts it once. Tatoeba counts direct sentence-ID pairs. DGT counts distinct filtered text pairs within each language pair. The two text sources have independent inventories.

## By language

| Language or pair | Gold train | Silver train | Gold valid | Gold test | Tatoeba text | DGT text |
|---|---:|---:|---:|---:|---:|---:|
| cz | 2,236 | 0 | 250 | 0 | 0 | 0 |
| de | 782 | 0 | 109 | 95 | 879,458 | 11,546,437 |
| en | 5,787 | 2,004 | 939 | 1,162 | 2,042,158 | 12,316,291 |
| es | 261 | 1,002 | 135 | 245 | 466,331 | 11,616,043 |
| fr | 692 | 0 | 77 | 0 | 754,623 | 12,284,825 |
| hi | 102 | 0 | 12 | 0 | 0 | 0 |
| it | 0 | 1,002 | 103 | 243 | 869,414 | 11,913,100 |
| ja | 531 | 0 | 122 | 579 | 0 | 0 |
| pt | 261 | 0 | 30 | 0 | 0 | 0 |
| ro | 403 | 0 | 45 | 0 | 0 | 0 |
| sv | 1,041 | 0 | 116 | 0 | 0 | 0 |

## By language pair

| Language or pair | Gold train | Silver train | Gold valid | Gold test | Tatoeba text | DGT text |
|---|---:|---:|---:|---:|---:|---:|
| cz–en | 2,236 | 0 | 250 | 0 | 0 | 0 |
| de–en | 782 | 0 | 109 | 95 | 587,173 | 2,961,725 |
| de–es | 0 | 0 | 0 | 0 | 100,450 | 2,772,073 |
| de–fr | 0 | 0 | 0 | 0 | 158,730 | 2,918,086 |
| de–it | 0 | 0 | 0 | 0 | 33,105 | 2,894,553 |
| en–es | 87 | 1,002 | 115 | 245 | 284,160 | 2,945,772 |
| en–fr | 518 | 0 | 57 | 0 | 444,341 | 3,342,986 |
| en–hi | 102 | 0 | 12 | 0 | 0 | 0 |
| en–it | 0 | 1,002 | 103 | 243 | 726,484 | 3,065,808 |
| en–ja | 531 | 0 | 122 | 579 | 0 | 0 |
| en–pt | 87 | 0 | 10 | 0 | 0 | 0 |
| en–ro | 403 | 0 | 45 | 0 | 0 | 0 |
| en–sv | 1,041 | 0 | 116 | 0 | 0 | 0 |
| es–fr | 87 | 0 | 10 | 0 | 61,724 | 2,984,606 |
| es–it | 0 | 0 | 0 | 0 | 19,997 | 2,913,592 |
| es–pt | 87 | 0 | 10 | 0 | 0 | 0 |
| fr–it | 0 | 0 | 0 | 0 | 89,828 | 3,039,147 |
| fr–pt | 87 | 0 | 10 | 0 | 0 | 0 |
| **Total** | 6,048 | 2,004 | 969 | 1,162 | 2,505,992 | 29,838,348 |

## Historical DGT screening

All 11 historical releases contributed unique filtered pairs. Later releases win ties. The comparison used two automated checks. Lingua predicted the labeled language of 500 segments per release. A multilingual sentence encoder compared all ten pairs in 100 sampled five-language units per release. The shuffled control pairs each sentence with a different unit in the same release. The comparisons estimate language and meaning agreement on short passages with all five languages present. The sample measures sentence-level agreement. Individual word links require separate annotation.

| Release | Retained bilingual pairs | Language ID correct | Mean translation cosine | Mean shuffled cosine | Cosine below 0.50 |
|---|---:|---:|---:|---:|---:|
| 2007 | 2,855,903 | 496/500 | 0.8579 | 0.2548 | 1.2% |
| 2011 | 8,318,812 | 486/500 | 0.8674 | 0.2212 | 1.9% |
| 2012 | 1,274,403 | 499/500 | 0.8727 | 0.1868 | 0.2% |
| 2013 | 2,178,129 | 485/500 | 0.8625 | 0.2061 | 0.7% |
| 2014 | 2,334,118 | 497/500 | 0.8656 | 0.2236 | 1.3% |
| 2015 | 948,951 | 493/500 | 0.8582 | 0.2635 | 2.6% |
| 2016 | 2,082,255 | 496/500 | 0.8553 | 0.2300 | 0.6% |
| 2017 | 2,718,614 | 496/500 | 0.8622 | 0.1879 | 0.5% |
| 2018 | 1,471,284 | 498/500 | 0.8617 | 0.2310 | 1.0% |
| 2019 | 1,952,372 | 500/500 | 0.8621 | 0.1859 | 1.5% |
| 2020 | 1,461,292 | 495/500 | 0.8778 | 0.2562 | 0.8% |
| 2021 | 2,242,215 | 495/500 | 0.8777 | 0.2407 | 0.8% |

Historical releases contributed **27,596,133** additional pairs beyond the **2,242,215** from 2021. The Commission published these translations for EU law. Their value is as candidate parallel text for labeling. Check overlap with any evaluation material before deriving training links.

## Verification and reproduction

Run `python datasets/audit_dgt.py` after preparation to reproduce the independent semantic check using the pinned multilingual MiniLM revision. This audit requires PyTorch and Transformers. The source URL and SHA-256 lists identify the downloads. Exclusions of malformed or duplicate labeled rows are recorded in `prepared/excluded.json`. The Tatoeba manifest records 1,691 direct links that could not be joined to the two sentence files in this weekly export.
