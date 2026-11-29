# Critical Thinking and System Limitations

## 1. How would you verify a model that reports 98% accuracy?

I would not rely on accuracy alone. I would first check whether the training and testing data were separated correctly and whether any data leakage or duplicate records exist.

I would evaluate precision, recall, F1-score and the confusion matrix to understand the types of incorrect predictions. I would also check performance for each suitability category rather than looking only at the overall result.

In this project, the model achieved 98% accuracy on 200 held-out test records. However, the dataset is synthetic and its labels are based on predefined scoring rules. Therefore, this result shows how well the model reproduces those labels, not necessarily how accurately it represents real recruiter decisions.

I would further validate it using independent resumes and job descriptions, including CampusPay's real-world test cases, and compare predictions with human evaluations.

## 2. What could cause incorrect predictions?

Incorrect predictions can happen because of incomplete resume information, different resume formats, unfamiliar skill names, ambiguous job descriptions or limitations in feature extraction.

For example, candidate C0100 was predicted as Suitable despite having zero years of experience against a requirement of four years. The model gave significant weight to skill coverage, qualification match and text similarity.

Other incorrect cases showed that text similarity could make a candidate appear more suitable even when important requirements were not satisfied.

These cases indicate that the system needs better extraction, feature evaluation and handling of mandatory requirements.

## 3. How would you improve the system without collecting more data?

I would improve the existing system in several ways:

- Improve skill extraction by recognizing synonyms, abbreviations and related technical terms.
- Improve experience extraction by handling employment dates and different resume section formats.
- Give appropriate importance to mandatory job requirements.
- Tune model parameters and decision thresholds using validation data.
- Review incorrect predictions and refine feature engineering.
- Use cross-validation to check whether performance remains consistent across different data splits.

After making changes, I would retrain and evaluate the model using data that was not used during training.

## 4. How would the system handle unseen skills, job roles or resume profiles?

The system should not automatically reject a candidate just because an unfamiliar skill or job title appears.

I would use general text-processing methods to extract relevant information and compare the resume with the job description. Known synonyms and abbreviations can be normalized, while unfamiliar terms should be preserved rather than discarded.

If important information cannot be identified confidently, the system should indicate that the information is unknown or needs review instead of treating it as a confirmed mismatch.

For unfamiliar job roles or profiles, the system can provide a preliminary comparison and flag the result for human review. It should not require manual changes for every new candidate.

## 5. How would you monitor the system after deployment?

I would monitor the system regularly using:

- Prediction accuracy, precision, recall and F1-score based on reviewed cases.
- False positive and false negative predictions.
- Performance across different job roles and candidate categories.
- Changes in resume formats, skills and job descriptions.
- Missing information and extraction failures.
- Feedback from recruiters who review the predictions.

I would also periodically review model performance, investigate unusual prediction patterns and retrain or update the model when necessary. Model versions and evaluation results should be recorded to make changes traceable.

## 6. What are three important limitations of this system, and how can they be addressed?

### Limitation 1: Synthetic dataset

The current model was trained and evaluated using a dataset of 1,000 records. Its labels are based on predefined rules rather than actual recruiter decisions.

**Evidence:** The model achieved 98% accuracy on the held-out test set, but this only measures agreement with the dataset labels.

**Improvement:** Evaluate the system on real, independently reviewed resumes and job descriptions. Use recruiter feedback to improve the dataset and labels.

### Limitation 2: Resume information extraction

The system uses text extraction and heuristic methods to identify skills, experience and qualifications. Different resume layouts, abbreviations and missing information can affect extraction.

**Evidence:** Experience information may not be identified correctly when it is written in an unfamiliar format or expressed through employment dates rather than an explicit number of years.

**Improvement:** Improve section detection, skill normalization and date-based experience extraction. Add OCR support for scanned resumes in a future version.

### Limitation 3: Limited contextual understanding

The current model uses a small set of numerical features, including skill match, experience match, qualification match and TF-IDF text similarity. It may not fully understand the context or practical importance of a candidate's experience.

**Evidence:** Some incorrect predictions occurred when high text similarity or skill coverage outweighed an important mismatch in experience or qualifications.

**Improvement:** Improve semantic matching, distinguish mandatory and preferred requirements, and evaluate predictions with human reviewers.

## Final Note

This system is intended to support initial resume screening, not replace recruiter decisions. Its predictions should be treated as recommendations that require human review, especially when information is incomplete or unfamiliar.