# 05 Use

## Implications

- **Betting:** We found no evidence that media-day language gives an advantage over the odds.
- **Method:** The pipeline from video to transcript, speaker, features and a test against a strong baseline can be transferred to other sports and interview formats.
- **LLMs as annotators:** Valid output is not the same as a valid measurement. The LLM always kept to the format but agreed only moderately with human labels, took about 24 times (first answer) to 51 times (full interview) as long as the word lists, and did not predict better.

## Limitations

- With 275 fights, small effects can go unnoticed.
- Confidence is hard to measure, even for humans.
- First answers are often short and are affected most by speaker errors.
- Later rounds only exist in fights without an early finish, and significant strikes describe grapplers poorly.
- Media days are staged: media training and trash talk shape what fighters say.
- All results are correlations and do not show causes.

## Next steps

- Collect more fights and find variants of the opening question automatically.
- Add voice features such as pitch and speaking rate.
- Fine-tune a model once many more human labels are available.
