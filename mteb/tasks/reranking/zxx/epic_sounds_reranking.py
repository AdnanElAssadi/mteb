from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_REFERENCE = "https://epic-kitchens.github.io/epic-sounds/"
_BIBTEX = r"""
@article{damen_rescaling_2022,
  author = {Damen, Dima and Doughty, Hazel and Farinella, Giovanni Maria and Furnari, Antonino and Ma, Jian and Kazakos, Evangelos and Moltisanti, Davide and Munro, Jonathan and Perrett, Toby and Price, Will and Wray, Michael},
  journal = {International Journal of Computer Vision (IJCV)},
  title = {Rescaling Egocentric Vision: Collection, Pipeline and Challenges for EPIC-KITCHENS-100},
  volume = {130},
  year = {2022},
}

@article{huh_epicsounds_2025,
  author = {Huh, Jaesung and Chalk, Jacob and Kazakos, Evangelos and Damen, Dima and Zisserman, Andrew},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  number = {11},
  pages = {9953--9965},
  title = {{EPIC-SOUNDS}: {A} {L}arge-{S}cale {D}ataset of {A}ctions that {S}ound},
  volume = {47},
  year = {2025},
}
"""
_DESC = (
    "Audio-video reranking across different kitchens on EPIC-SOUNDS, the human "
    "sound-event annotations of the egocentric EPIC-KITCHENS-100 videos. Each item "
    "is a 1-second window (the loudest second) inside one annotated sound event of "
    "one of six action-sound classes: water, cut / chop, rustle, scrub / scrape / "
    "scour / wipe, open / close and stir / mix / whisk. The audio (48 kHz mono) and "
    "the silent video (640x360, 30 frames) of a window are separate items; all "
    "files have the same length, format and size. A window is used only if no "
    "other annotated sound overlaps it, if it lies inside a compatible "
    "EPIC-KITCHENS-100 visual action annotation, if the event is louder than its "
    "surroundings, and if the action was found clearly visible in a check of four "
    "of its frames (made by a vision-language model, not by a person). Classes are "
    "balanced. Each query is ranked against the clips recorded "
    "by other participants (other kitchens), given as `top_ranked`; the relevant "
    "clips are those of the same sound class. Relevance is coarse (six classes), "
    "so the task can be solved by naming the class on each side: a zero-shot audio "
    "classifier (CLAP) paired with a zero-shot image classifier (SigLIP), with no "
    "audio-video model, scores nDCG@10 0.586 (A2V) and 0.597 (V2A), not below five "
    "of the six audio-video embedding models evaluated on it; the same holds on the "
    "GreatestHits material-retrieval tasks (see the dataset card). The "
    "clips come from the training and validation splits of EPIC-SOUNDS, so models "
    "trained on EPIC-KITCHENS or EPIC-SOUNDS have seen this data. "
)

# Hugging Face Hub location of each dataset. PLACEHOLDER: the datasets are not uploaded yet. After the upload,
# replace "path" with the hub repository and "revision" with its commit hash, delete `is_beta=True` below, and
# rerun `pytest tests/test_tasks/ tests/test_validate_metadata/ -k EPICSounds` (test_dataset_on_hf skips beta tasks).
_HUB_A2V = {
    "path": "PLACEHOLDER-NOT-UPLOADED/EPICSounds-A2V",
    "revision": "PLACEHOLDER-NOT-UPLOADED",
}
_HUB_V2A = {
    "path": "PLACEHOLDER-NOT-UPLOADED/EPICSounds-V2A",
    "revision": "PLACEHOLDER-NOT-UPLOADED",
}

_COMMON = dict(
    reference=_REFERENCE,
    type="Any2AnyReranking",
    eval_splits=["test"],
    eval_langs=["zxx-Zxxx"],
    main_score="ndcg_at_10",
    date=("2017-05-01", "2020-07-01"),
    domains=["Activity", "Egocentric", "AudioScene"],
    task_subtypes=["Environment Sound Reranking"],
    license="cc-by-nc-4.0",
    annotations_creators="human-annotated",
    dialect=[],
    sample_creation="found",
    bibtex_citation=_BIBTEX,
    is_beta=True,
)


class EPICSoundsA2VReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EPICSoundsA2VReranking",
        description=_DESC
        + "The query is the sound of an action; rank the silent video clips from other kitchens so that those showing the same kind of sounding action come first.",
        dataset=_HUB_A2V,
        category="a2v",
        modalities=["audio", "video"],
        prompt={"query": "Retrieve videos that show the action making this sound."},
        **_COMMON,
    )


class EPICSoundsV2AReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EPICSoundsV2AReranking",
        description=_DESC
        + "The query is a silent video clip of an action; rank the sounds from other kitchens so that those of the same kind of sounding action come first.",
        dataset=_HUB_V2A,
        category="v2a",
        modalities=["video", "audio"],
        prompt={"query": "Retrieve sounds made by the action shown in this video."},
        **_COMMON,
    )
