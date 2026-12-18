from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class WikiVideoCaptionIT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WikiVideoCaptionIT2VRetrieval",
        description=(
            "Composed image + text to video retrieval built from English Wikipedia "
            "articles that embed a Wikimedia Commons video. The query is the article's "
            "lead photo (image) together with the caption Wikipedia editors wrote for "
            "the video in that article (text); the corpus is the captioned videos "
            "(silent). The photo identifies the subject and the caption says which "
            "footage of it is meant. Captions that repeat a word of the article title, "
            "photos that are frames or crops of the target video, and synthetic media "
            "(animations, simulations, virtual worlds) were removed. All media are "
            "public domain, CC0, CC BY or CC BY-SA on Wikimedia Commons."
        ),
        reference="https://commons.wikimedia.org/",
        dataset={
            # PLACEHOLDER: not published. Built locally under
            # moeb_runs/audit/fallbacks/ivt (see REPORT.md there).
            "path": "mteb/WikiVideoCaptionIT2VRetrieval",
            "revision": "0000000000000000000000000000000000000000",
        },
        type="Any2AnyRetrieval",
        category="it2v",
        modalities=["image", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2004-01-01", "2026-12-01"),
        domains=["Encyclopaedic", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation="",
        prompt={
            "query": "Given a photo of a subject and a caption, retrieve the video of that subject that the caption describes."
        },
        is_beta=True,
    )
