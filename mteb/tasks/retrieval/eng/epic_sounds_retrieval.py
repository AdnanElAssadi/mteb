from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_REFERENCE = "https://epic-kitchens.github.io/epic-sounds/"
_BIBTEX = r"""
@article{huh_epicsounds_2025,
  author = {Huh, Jaesung and Chalk, Jacob and Kazakos, Evangelos and Damen, Dima and Zisserman, Andrew},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  title = {{EPIC-SOUNDS}: {A} {L}arge-{S}cale {D}ataset of {A}ctions that {S}ound},
  year = {2025},
}

@article{damen_rescaling_2022,
  author = {Damen, Dima and Doughty, Hazel and Farinella, Giovanni Maria and Furnari, Antonino and Ma, Jian and Kazakos, Evangelos and Moltisanti, Davide and Munro, Jonathan and Perrett, Toby and Price, Will and Wray, Michael},
  journal = {International Journal of Computer Vision (IJCV)},
  title = {Rescaling Egocentric Vision: Collection, Pipeline and Challenges for EPIC-KITCHENS-100},
  volume = {130},
  year = {2022},
}
"""
_DESC = (
    "Audio-video retrieval across different kitchens on EPIC-SOUNDS, the human "
    "sound-event annotations of the egocentric EPIC-KITCHENS-100 videos. Each item "
    "is one annotated sound segment of the official validation split (1-20 s, cut "
    "at the annotated boundaries) from six action-sound classes: water, cut / "
    "chop, rustle, scrub / scrape / scour / wipe, open / close and stir / mix / "
    "whisk. The audio (16 kHz mono) and the silent video (360p) of a segment are "
    "separate items. Segments that overlap any other annotated sound are excluded. "
    "Because the sound labels were assigned from the audio alone, a segment is kept "
    "only if the independent EPIC-KITCHENS-100 visual action annotations show a "
    "compatible action for at least half of it. The classes are balanced. A query "
    "is only compared with clips recorded by other participants (a different "
    "kitchen), given as `top_ranked`; the relevant clips are those of the same "
    "sound class. "
)
# The local build; to be replaced by the hub path and revision once the dataset is uploaded.
_LOCAL = "/data/home/niklas/adnan/moeb_runs/audit/build_epicsounds/dataset_final"


class EPICSoundsA2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EPICSoundsA2VRetrieval",
        description=_DESC
        + "The query is the sound of an action; retrieve the silent video clips from other kitchens that show the same kind of sounding action.",
        reference=_REFERENCE,
        dataset={
            "path": f"{_LOCAL}/EPICSounds-A2V",
            "revision": "local",
        },
        type="Any2AnyRetrieval",
        category="a2v",
        modalities=["audio", "video"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2017-05-01", "2020-07-01"),
        domains=["Activity", "Scene"],
        task_subtypes=["Environment Sound Retrieval"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Retrieve videos that show the action making this sound."
        },
        is_beta=True,
    )


class EPICSoundsV2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EPICSoundsV2ARetrieval",
        description=_DESC
        + "The query is a silent video clip of an action; retrieve the sounds from other kitchens of the same kind of sounding action.",
        reference=_REFERENCE,
        dataset={
            "path": f"{_LOCAL}/EPICSounds-V2A",
            "revision": "local",
        },
        type="Any2AnyRetrieval",
        category="v2a",
        modalities=["video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2017-05-01", "2020-07-01"),
        domains=["Activity", "Scene"],
        task_subtypes=["Environment Sound Retrieval"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Retrieve sounds made by the action shown in this video."
        },
        is_beta=True,
    )
