from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

# Placeholder: the dataset has not been uploaded. Replace with the hub path and revision before merging.
_DATASET_PATH = "PLACEHOLDER/FlickrSounds-T2VA"
_DATASET_REVISION = "PLACEHOLDER"

_BIBTEX = r"""
@article{thomee_yfcc100m_2016,
  author = {Thomee, Bart and Shamma, David A. and Friedland, Gerald and Elizalde, Benjamin and Ni, Karl and Poland, Douglas and Borth, Damian and Li, Li-Jia},
  journal = {Communications of the ACM},
  number = {2},
  pages = {64--73},
  title = {{YFCC100M}: The New Data in Multimedia Research},
  volume = {59},
  year = {2016},
}
"""


class FlickrSoundsT2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FlickrSoundsT2VARetrieval",
        description=(
            "Text to video-with-audio retrieval on Flickr videos (YFCC100M). Each query is the title and description that "
            "the uploader wrote for their own video, naming something that can be heard in it (singing, barking, bagpipes, "
            "a train rumbling, ...); the relevant item is that video with its original soundtrack. One video per uploader. "
            "Media and texts are under per-item Creative Commons licences (BY, BY-SA, BY-NC, BY-NC-SA 2.0)."
        ),
        reference="https://arxiv.org/abs/1503.01817",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="t2va",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2005-01-01", "2014-03-21"),
        domains=["Web", "Social"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "video", "audio"],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Find the video, with its sound, that this description was written for."
        },
    )
