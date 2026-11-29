# Error Analysis

## Test Set Results

The model was evaluated on 200 unseen test records.

- Correct predictions: 196
- Incorrect predictions: 4
- Accuracy: 98%

## Misclassified Candidates

| Candidate ID | Job Role | Actual Label | Predicted Label |
|---|---|---|---|
| C0926 | Data Analyst | Unsuitable | Partially Suitable |
| C0255 | Data Analyst | Unsuitable | Partially Suitable |
| C0826 | Backend Developer | Unsuitable | Partially Suitable |
| C0100 | Web Developer | Partially Suitable | Suitable |

## Reasons for Incorrect Predictions

1. **C0926:** Limited skill coverage and qualification mismatch were not sufficiently reflected in the final prediction. Text similarity and experience may have influenced the result.

2. **C0255:** The candidate had some relevant skills but insufficient experience and an unmatched qualification. High text similarity may have contributed to the overly positive prediction.

3. **C0826:** The candidate matched the qualification requirement but had low skill coverage and a significant experience gap.

4. **C0100:** The candidate had strong skill coverage and matching qualifications but no professional experience. The model predicted Suitable despite this gap.

## Challenging Correctly Classified Case

Candidate C0103, applying for a Web Developer role, had five years of experience against the required three years. However, the candidate matched only 33.3% of the required skills and did not meet the qualification requirement. The model correctly predicted Unsuitable.

## Key Observations

- Text similarity does not always indicate actual job suitability.
- Experience gaps need careful consideration.
- Qualification matching should be evaluated in the context of job requirements.
- A strong score in one feature can sometimes compensate for a weak score in another.

## Possible Improvements

- Give greater importance to mandatory skills and minimum experience requirements.
- Improve skill extraction to recognize equivalent skills and different terminology.
- Test the system on real-world resumes and job descriptions.
- Collect recruiter feedback to improve the quality of future predictions.

## Limitation

The 98% accuracy represents performance on a random held-out test set from the prepared dataset. It does not guarantee the same performance on new or confidential CampusPay data. The dataset labels are based on predefined scoring assumptions and may not fully represent real recruiter decisions.