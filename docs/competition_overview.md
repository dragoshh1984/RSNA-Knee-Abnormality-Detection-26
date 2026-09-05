# RSNA Knee Abnormality Detection — competition overview

Source: https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/overview (fetched 2026-08-14)

The knee is the most commonly injured and imaged joint in the body. Osteoarthritis alone affects an
estimated 654 million people worldwide, while acute knee injuries account for 15 to 40 percent of
all sports-related trauma. MRIs show clinicians ligaments, cartilage, menisci, and bone in detail,
without exposing patients to radiation.

Reading those scans isn't always straightforward. ACL and MCL tears, meniscal damage, cartilage
loss, fractures, and other abnormalities can be subtle, and radiologists don't always interpret them
the same way. Access to musculoskeletal radiologists is also limited, especially outside major
medical centers, leading to delays and inconsistent diagnoses.

In this competition, you will develop multimodal machine learning models to detect twelve clinically
important knee abnormalities. You'll work with the first RSNA AI Challenge dataset that pairs every
imaging study with its original radiology report, enabling your models to learn from both visual
scans and written diagnostic text.

High-performing models can act as robust decision support tools, delivering the accuracy,
consistency, and speed needed to elevate expert-level knee MRI interpretation and improve care
across disparate clinic settings.

## Evaluation

Submissions are evaluated by the average area under the ROC curve between the predicted confidence
scores and the observed targets across the twelve targets:

Final Score = (1/12) * sum_i AUC_i   — i.e. the macro-averaged ROC AUC.

## Submission file

For each row in the test set, predict a confidence score for each of the twelve target labels.
Header + format:

```
StudyInstanceUID,ACL,MCL,Medial Meniscus,Lateral Meniscus,Medial OA,Lateral OA,PF OA,Effusion,Synovitis,Baker's,Contusion,Fracture
<uid>,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5
...
```
