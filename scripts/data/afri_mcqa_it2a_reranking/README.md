# AfriMCQAIT2AReranking

`create_data.py` builds [mteb/AfriMCQAIT2AReranking](https://huggingface.co/datasets/mteb/AfriMCQAIT2AReranking)
from the `all_dev` config of [Atnafu/Afri-MCQA](https://huggingface.co/datasets/Atnafu/Afri-MCQA) at revision
`8b8c53df57b0c2cf9d9798c53515ba1dd14df669` (CC BY-NC 4.0). Only `dev` has an answer key. Sesotho and Zulu have no
English recordings, so 14 of the 16 languages remain.

Why each filter:

- **Self-made photos only.** The paper says annotators used their own photos and otherwise open-licence images from
  websites. Only rows the source marks `self_made == "Yes"` are kept.
- **`drop_photos.json` (275 photos).** The self-made flag is not always right, so the photos were screened. Each id
  lists its reasons:
  - `web_or_media_photo`: Qwen3-VL-8B-Instruct rated the chance that the photo comes from the internet or media
    at 70/100 or more;
  - `credit_watermark`: a visible credit or watermark, read by Qwen3-VL-8B-Instruct;
  - `credit_in_file_metadata`: a credit or source URL in the image file's metadata;
  - `graphic_not_photo`: a transparent graphic, not a photo;
  - `public_figure_category`: the whole "Public figure and pop culture" category, because 37 of its 39 photos
    showing a public figure looked like press, official or studio images;
  - `child_face`: an unblurred child's face. Qwen3-VL-8B-Instruct flagged photos with children, and Claude
    (an AI assistant) confirmed these five on contact sheets.
- **Four distinct options, one copy per (question, photo).** Repeated options make the answer ambiguous.
- **Photos at most 1024 px.** Keeps the dataset small; the models resize below this anyway.
- **Recordings cut to the speech, padded with digital silence and normalised.** In the source, the correct
  recording differs from the wrong ones in leading silence, level and the background noise before and after the
  speech, which would let a model pick it without understanding it.
- **Correct recording at most 1.2 times the longest wrong one.** Annotators often wrote the correct option
  longest, so "pick the longest recording" scored 0.37. The ratios 1.5, 1.3, 1.2 and 1.1 were tried; 1.2 is the
  loosest that brings this rule down to chance (1.1 makes the shortest recording a cue instead).

The source gives no collection period. The task's end date is the first upload of the source to the Hub
(2026-01-12); the start date is an estimate.
