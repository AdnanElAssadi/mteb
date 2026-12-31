from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ACLTalksIT2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ACLTalksIT2VARetrieval",
        description=(
            "Retrieve the recorded conference talk for a paper from one of the paper's "
            "figures and its caption. Queries are figures cropped from ACL Anthology "
            "papers (image) with their author-written captions (text); documents are "
            "the authors' own recorded presentations of those papers (slides as video, "
            "speech as audio), complete talks of 90 to 300 seconds. A talk is relevant "
            "to a query iff it presents the paper the figure comes from. The paper "
            "title is neither in the caption nor in the figure; about half of the "
            "figures are also shown on a slide of the talk."
        ),
        reference="https://aclanthology.org/",
        dataset={
            # not published yet: built locally by
            # moeb_runs/audit/build_allfour/routeB (see the dataset card there)
            "path": "mteb/ACLTalksIT2VARetrieval",
            "revision": "0000000000000000000000000000000000000000",
        },
        type="Any2AnyRetrieval",
        category="it2va",
        modalities=["image", "text", "video", "audio"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2021-01-01", "2025-12-31"),
        domains=["Academic", "Spoken"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{gildea_acl_2018,
  address = {Melbourne, Australia},
  author = {Gildea, Daniel and Kan, Min-Yen and Madnani, Nitin and Teichmann, Christoph and Villalba, Mart{\'i}n},
  booktitle = {Proceedings of Workshop for {NLP} Open Source Software ({NLP}-{OSS})},
  doi = {10.18653/v1/W18-2504},
  pages = {23--28},
  publisher = {Association for Computational Linguistics},
  title = {The {ACL} {A}nthology: Current State and Future Directions},
  url = {https://aclanthology.org/W18-2504},
  year = {2018},
}
""",
        prompt={
            "query": "Given a figure from a scientific paper and its caption, retrieve the recorded conference talk that presents the paper."
        },
        is_beta=True,
    )
