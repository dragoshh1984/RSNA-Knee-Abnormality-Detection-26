# Grade-vs-rank check (2026-10-19)

Per-fold rank-normalised OOF vs report grade (within report-positives) and vs gold within report-positives.
Runs: indri-cv5, loris-cv5, ruru-cv5. Script: `scripts/grade_rank_check.py`.

## Spearman(grade, OOF rank) within report-positives

| label | indri-cv5 | loris-cv5 | ruru-cv5 |
|---|---|---|---|
| ACL | 0.722 | 0.691 | 0.715 |
| Baker's | 0.587 | 0.574 | 0.612 |
| Contusion | 0.443 | 0.451 | 0.453 |
| Effusion | 0.635 | 0.621 | 0.627 |
| Fracture | 0.154 | 0.218 | 0.135 |
| Lateral Meniscus | 0.493 | 0.506 | 0.501 |
| Lateral OA | 0.382 | 0.381 | 0.372 |
| MCL | 0.429 | 0.431 | 0.439 |
| Medial Meniscus | 0.589 | 0.587 | 0.598 |
| Medial OA | 0.544 | 0.527 | 0.534 |
| PF OA | 0.467 | 0.45 | 0.471 |
| Synovitis | 0.399 | 0.411 | 0.399 |

## Full table

| run | label | n_report_pos | spearman_grade | n_gold_pos_report | gold_pos_rate_in_report_pos | auc_gold_in_report_pos | auc_gold |
|---|---|---|---|---|---|---|---|
| loris-cv5 | ACL | 1226 | 0.691 | 32 | 0.719 | 0.966 | 0.988 |
| loris-cv5 | MCL | 767 | 0.431 | 18 | 0.5 | 0.691 | 0.882 |
| loris-cv5 | Medial Meniscus | 2347 | 0.587 | 32 | 0.781 | 0.914 | 0.967 |
| loris-cv5 | Lateral Meniscus | 1121 | 0.506 | 30 | 0.667 | 0.905 | 0.909 |
| loris-cv5 | Medial OA | 1619 | 0.527 | 22 | 0.636 | 0.964 | 0.976 |
| loris-cv5 | Lateral OA | 1087 | 0.381 | 16 | 0.562 | 0.683 | 0.775 |
| loris-cv5 | PF OA | 1991 | 0.45 | 24 | 0.667 | 0.875 | 0.888 |
| loris-cv5 | Effusion | 2666 | 0.621 | 50 | 0.68 | 0.908 | 0.935 |
| loris-cv5 | Synovitis | 580 | 0.411 | 16 | 0.812 | 0.744 | 0.743 |
| loris-cv5 | Baker's | 1114 | 0.574 | 16 | 0.688 | 0.855 | 0.961 |
| loris-cv5 | Contusion | 1297 | 0.451 | 36 | 0.444 | 0.831 | 0.907 |
| loris-cv5 | Fracture | 314 | 0.218 | 19 | 0.684 | 0.846 | 0.947 |
| ruru-cv5 | ACL | 1226 | 0.715 | 32 | 0.719 | 0.923 | 0.98 |
| ruru-cv5 | MCL | 767 | 0.439 | 18 | 0.5 | 0.556 | 0.887 |
| ruru-cv5 | Medial Meniscus | 2347 | 0.598 | 32 | 0.781 | 0.92 | 0.963 |
| ruru-cv5 | Lateral Meniscus | 1121 | 0.501 | 30 | 0.667 | 0.87 | 0.87 |
| ruru-cv5 | Medial OA | 1619 | 0.534 | 22 | 0.636 | 0.946 | 0.976 |
| ruru-cv5 | Lateral OA | 1087 | 0.372 | 16 | 0.562 | 0.635 | 0.775 |
| ruru-cv5 | PF OA | 1991 | 0.471 | 24 | 0.667 | 0.844 | 0.878 |
| ruru-cv5 | Effusion | 2666 | 0.627 | 50 | 0.68 | 0.84 | 0.879 |
| ruru-cv5 | Synovitis | 580 | 0.399 | 16 | 0.812 | 0.462 | 0.756 |
| ruru-cv5 | Baker's | 1114 | 0.612 | 16 | 0.688 | 0.745 | 0.952 |
| ruru-cv5 | Contusion | 1297 | 0.453 | 36 | 0.444 | 0.884 | 0.923 |
| ruru-cv5 | Fracture | 314 | 0.135 | 19 | 0.684 | 0.91 | 0.931 |
| indri-cv5 | ACL | 1226 | 0.722 | 32 | 0.719 | 0.942 | 0.985 |
| indri-cv5 | MCL | 767 | 0.429 | 18 | 0.5 | 0.642 | 0.882 |
| indri-cv5 | Medial Meniscus | 2347 | 0.589 | 32 | 0.781 | 0.891 | 0.957 |
| indri-cv5 | Lateral Meniscus | 1121 | 0.493 | 30 | 0.667 | 0.88 | 0.859 |
| indri-cv5 | Medial OA | 1619 | 0.544 | 22 | 0.636 | 0.955 | 0.968 |
| indri-cv5 | Lateral OA | 1087 | 0.382 | 16 | 0.562 | 0.746 | 0.771 |
| indri-cv5 | PF OA | 1991 | 0.467 | 24 | 0.667 | 0.844 | 0.872 |
| indri-cv5 | Effusion | 2666 | 0.635 | 50 | 0.68 | 0.912 | 0.939 |
| indri-cv5 | Synovitis | 580 | 0.399 | 16 | 0.812 | 0.744 | 0.777 |
| indri-cv5 | Baker's | 1114 | 0.587 | 16 | 0.688 | 0.745 | 0.956 |
| indri-cv5 | Contusion | 1297 | 0.443 | 36 | 0.444 | 0.822 | 0.892 |
| indri-cv5 | Fracture | 314 | 0.154 | 19 | 0.684 | 0.846 | 0.909 |
