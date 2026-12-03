# CoralClear AI - Final Manuscript Tables

All performance metrics in Table 1 are percentages.
Pairwise differences and confidence intervals in Tables 2 and 3
are expressed in percentage points.

Bootstrap confidence intervals are pointwise 95% intervals.
Permutation p-values are reported before and after Holm correction.

## Table 1. Test-set model performance

| Model | Decision threshold | True negatives | False positives | False negatives | True positives | Accuracy (%) | Precision (%) | Recall (%) | Specificity (%) | F1-score (%) | ROC-AUC (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stage 1 | 0.45 | 854 | 120 | 108 | 483 | 85.43130990415335 | 80.09950248756219 | 81.7258883248731 | 87.67967145790554 | 80.90452261306532 | 91.7902695115299 |
| Stage 2 | 0.35 | 863 | 111 | 65 | 526 | 88.75399361022365 | 82.574568288854 | 89.00169204737732 | 88.60369609856262 | 85.66775244299674 | 95.11616756480682 |
| A1 | 0.58 | 900 | 74 | 91 | 500 | 89.45686900958466 | 87.10801393728222 | 84.60236886632826 | 92.40246406570843 | 85.83690987124464 | 94.85628020582524 |
| A2 | 0.51 | 857 | 117 | 99 | 492 | 86.19808306709265 | 80.78817733990148 | 83.24873096446701 | 87.98767967145791 | 82.0 | 92.08490116984056 |
| E1 - CLAHE | 0.47 | 834 | 140 | 106 | 485 | 84.28115015974441 | 77.60000000000001 | 82.06429780033841 | 85.62628336755647 | 79.76973684210526 | 91.02884819173293 |
| E2 - LAB | 0.45 | 827 | 147 | 84 | 507 | 85.23961661341853 | 77.52293577981652 | 85.78680203045685 | 84.90759753593429 | 81.44578313253012 | 91.7520507822679 |
| E3 - DCP | 0.39 | 819 | 155 | 91 | 500 | 84.28115015974441 | 76.33587786259542 | 84.60236886632826 | 84.08624229979466 | 80.25682182985554 | 91.24217818961354 |

## Table 2. Training-ablation paired comparisons

| Experiment_Family | Comparison | Metric | Difference (percentage points) | 95% CI lower (percentage points) | 95% CI upper (percentage points) | Raw permutation p-value | Holm-adjusted p-value | Significant after correction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training ablations | A1 - A2 | accuracy | 3.258785942492 | 1.98083067092651 | 4.5367412140575 | 1.999960000799984e-05 | 0.0002399952000959 | True |
| Training ablations | A1 - A2 | f1 | 3.83690987124464 | 2.21100561011298 | 5.48982483589918 | 1.999960000799984e-05 | 0.0002399952000959 | True |
| Training ablations | A1 - A2 | precision | 6.31983659738074 | 4.16693242762016 | 8.54814104472348 | 1.999960000799984e-05 | 0.0002399952000959 | True |
| Training ablations | A1 - A2 | recall | 1.35363790186124 | -0.8460236886632799 | 3.55329949238578 | 0.2891742165156697 | 0.2891742165156697 | False |
| Training ablations | A1 - A2 | roc_auc | 2.77137903598467 | 2.12026218048273 | 3.4608839992078297 | 1.999960000799984e-05 | 0.0002399952000959 | True |
| Training ablations | Stage 2 - A1 | accuracy | -0.70287539936101 | -1.66134185303514 | 0.25559105431309 | 0.2067358652826943 | 0.4134717305653887 | False |
| Training ablations | Stage 2 - A1 | f1 | -0.16915742824789 | -1.4207770927202898 | 1.10433559038592 | 0.7682646347073059 | 0.7682646347073059 | False |
| Training ablations | Stage 2 - A1 | precision | -4.53344564842822 | -6.1754628834649505 | -2.99649206163969 | 1.999960000799984e-05 | 0.0002399952000959 | True |
| Training ablations | Stage 2 - A1 | recall | 4.39932318104906 | 2.87648054145515 | 6.09137055837563 | 1.999960000799984e-05 | 5.9998800023999525e-05 | True |
| Training ablations | Stage 2 - A1 | roc_auc | 0.25988735898158 | 0.07886521643959 | 0.45237077726471 | 0.0468590628187436 | 0.1874362512749745 | False |
| Training ablations | Stage 2 - A2 | accuracy | 2.55591054313099 | 1.15015974440894 | 3.96166134185304 | 0.0006199876002479 | 0.0030999380012399 | True |
| Training ablations | Stage 2 - A2 | f1 | 3.66775244299675 | 1.8428461165113899 | 5.49758007554217 | 5.999880002399952e-05 | 0.0003599928001439 | True |
| Training ablations | Stage 2 - A2 | precision | 1.7863909489525198 | -0.53525651695135 | 4.061229132860699 | 0.1288974220515589 | 0.3866922661546769 | False |
| Training ablations | Stage 2 - A2 | recall | 5.75296108291031 | 3.3840947546531304 | 8.12182741116751 | 1.999960000799984e-05 | 5.9998800023999525e-05 | True |
| Training ablations | Stage 2 - A2 | roc_auc | 3.03126639496625 | 2.30997039785695 | 3.79391679435196 | 1.999960000799984e-05 | 0.0002399952000959 | True |

## Table 3. Image-enhancement paired comparisons

| Experiment_Family | Comparison | Metric | Difference (percentage points) | 95% CI lower (percentage points) | 95% CI upper (percentage points) | Raw permutation p-value | Holm-adjusted p-value | Significant after correction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Image enhancement | E1_CLAHE vs E2_LAB | accuracy | -0.95846645367412 | -2.30031948881789 | 0.44728434504792 | 0.2060358792824143 | 1.0 | False |
| Image enhancement | E1_CLAHE vs E2_LAB | f1 | -1.6760462904248399 | -3.4101125359357902 | 0.07325350944303001 | 0.0626587468250635 | 0.6892462150756986 | False |
| Image enhancement | E1_CLAHE vs E2_LAB | precision | 0.07706422018348001 | -1.94140032460685 | 2.19680586811396 | 0.9467210655786884 | 1.0 | False |
| Image enhancement | E1_CLAHE vs E2_LAB | recall | -3.7225042301184397 | -6.09137055837563 | -1.35363790186124 | 0.0032999340013199 | 0.0098998020039599 | True |
| Image enhancement | E1_CLAHE vs E2_LAB | roc_auc | -0.72320259053496 | -1.38144202739936 | -0.0363077927989 | 0.0342793144137117 | 0.4113517729645407 | False |
| Image enhancement | E1_CLAHE vs E3_DCP | accuracy | 0.0 | -1.46964856230032 | 1.53354632587859 | 1.0 | 1.0 | False |
| Image enhancement | E1_CLAHE vs E3_DCP | f1 | -0.48708498775028 | -2.3981167260793 | 1.4598822278063601 | 0.6441071178576429 | 1.0 | False |
| Image enhancement | E1_CLAHE vs E3_DCP | precision | 1.26412213740457 | -0.9562902772592999 | 3.5017519613766597 | 0.2658946821063578 | 1.0 | False |
| Image enhancement | E1_CLAHE vs E3_DCP | recall | -2.5380710659898402 | -5.07614213197969 | 0.16920473773265 | 0.0783584328313433 | 0.1567168656626867 | False |
| Image enhancement | E1_CLAHE vs E3_DCP | roc_auc | -0.21332999788060003 | -0.9916109889270001 | 0.5753699399270901 | 0.6081478370432591 | 1.0 | False |
| Image enhancement | E2_LAB vs E3_DCP | accuracy | 0.95846645367412 | -0.44728434504792 | 2.36421725239616 | 0.2016359672806544 | 1.0 | False |
| Image enhancement | E2_LAB vs E3_DCP | f1 | 1.18896130267456 | -0.51099109151284 | 2.91883008897433 | 0.1699166016679666 | 1.0 | False |
| Image enhancement | E2_LAB vs E3_DCP | precision | 1.18705791722109 | -0.85504224237935 | 3.2652053705331 | 0.2602947941041179 | 1.0 | False |
| Image enhancement | E2_LAB vs E3_DCP | recall | 1.1844331641285901 | -1.0152284263959401 | 3.55329949238578 | 0.3841723165536689 | 0.3841723165536689 | False |
| Image enhancement | E2_LAB vs E3_DCP | roc_auc | 0.50987259265435 | -0.13585021037672002 | 1.1582099042099498 | 0.1640767184656306 | 1.0 | False |

## Table 4. McNemar exact tests

| Experiment_Family | Comparison | First_Only_Correct | Second_Only_Correct | Discordant_Pairs | Raw_P_Value | Holm_Adjusted_P_Value | Significant |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Training ablations | Stage 2 - A1 | 26 | 37 | 63 | 0.2073678998568542 | 0.2073678998568542 | False |
| Training ablations | Stage 2 - A2 | 86 | 46 | 132 | 0.0006312889165112 | 0.0012625778330225 | True |
| Training ablations | A1 - A2 | 80 | 29 | 109 | 1.080908243358372e-06 | 3.242724730075116e-06 | True |
| Image enhancement | E1_CLAHE vs E2_LAB | 54 | 69 | 123 | 0.2066471089849432 | 0.6087728716543126 | False |
| Image enhancement | E1_CLAHE vs E3_DCP | 74 | 74 | 148 | 1.0 | 1.0 | False |
| Image enhancement | E2_LAB vs E3_DCP | 68 | 53 | 121 | 0.2029242905514375 | 0.6087728716543126 | False |
