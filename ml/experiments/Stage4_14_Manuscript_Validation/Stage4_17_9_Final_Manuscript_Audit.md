\# Stage 4.17.9 — Final Manuscript Audit



\*\*Project:\*\* CoralClear AI

\*\*Stage:\*\* 4.17.9

\*\*Audit date:\*\* 30 November 2026

\*\*Parent directory:\*\* `ml/experiments/Stage4\_14\_Manuscript\_Validation/`



\## 1. Objective



The objective of this stage was to audit the manuscript's figures, research tables, and numerical consistency before final manuscript integration.



\## 2. Figure Generation and Verification



The figure-generation script was executed:



`ml/src/stage4\_14\_5\_generate\_roc\_confusion\_figures.py`



The following figures were generated:



\- `figures/Figure\_7\_Actual\_ROC\_Curves.png`

\- `figures/Figure\_8\_Confusion\_Matrices.png`



Figure 7 presents ROC curves for the seven evaluated configurations.



Figure 8 presents confusion matrices for the seven configurations. Its layout was adjusted to improve readability and reduce repeated axis labels.



\### File-system issue



OneDrive-managed placeholder/reparse-point PNG files caused Matplotlib save failures. Existing files were renamed before regenerating the figures. The subsequent generation completed successfully.



\## 3. Manuscript Tables



The following files were identified in `final\_manuscript\_tables/`:



\- `CoralClear\_AI\_Final\_Manuscript\_Tables.md`

\- `Table\_1\_Test\_Performance.csv`

\- `Table\_2\_Training\_Comparisons.csv`

\- `Table\_3\_Enhancement\_Comparisons.csv`

\- `Table\_4\_McNemar\_Tests.csv`



\## 4. Numerical Cross-Verification



The numerical cross-check file was:



`metric\_crosscheck.csv`



Recorded audit outcome:



\- 35 checks passed.

\- No review-required entries were reported.

\- Table 1 was compared against recomputed test metrics.

\- All seven configurations matched for threshold, confusion-matrix counts, accuracy, precision, recall, specificity, F1-score, and ROC-AUC.



\*\*Scope limitation:\*\* The available audit evidence does not establish that Tables 2, 3, and 4 have all been independently cross-verified against every original statistical output.



\## 5. Evaluation Configurations



The seven evaluated configurations were:



1\. Stage 1

2\. Stage 2

3\. A1

4\. A2

5\. E1 — CLAHE

6\. E2 — LAB correction

7\. E3 — Dark Channel Prior (DCP)



The threshold for each configuration was selected using validation data, according to the recorded threshold-provenance audit.



\## 6. Outstanding Items



\- Complete verification of Tables 2, 3, and 4 against original statistical outputs.

\- Integrate Figures 7 and 8 into the complete manuscript.

\- Confirm captions, references, and figure numbering.

\- Complete the manuscript-wide scientific consistency review.

\- Improve incomplete training metadata where source records permit.



\## 7. Stage Outcome



\*\*Status: Core figure generation and Table 1 numerical audit completed.\*\*



The audit supports progression to final manuscript integration, subject to completion of the outstanding checks.



This stage does not establish external validation, publication readiness, or generalization to independent reef populations.
