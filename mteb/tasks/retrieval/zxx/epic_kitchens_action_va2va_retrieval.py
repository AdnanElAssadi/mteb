from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

# PLACEHOLDER: local build path. Replace with the Hugging Face Hub dataset path and revision
# once the dataset is uploaded (not uploaded yet).
_PATH = "/data/home/niklas/adnan/moeb_runs/audit/fallbacks/va2va/dataset/EPICKitchensActionVA2VA"
_REVISION = "local"


class EPICKitchensActionVA2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EPICKitchensActionVA2VARetrieval",
        description=(
            "Cross-kitchen action retrieval with sound. The query is an egocentric "
            "EPIC-KITCHENS-100 clip of one kitchen action, video with its own soundtrack "
            "(e.g. rinse knife, turn on tap, put down pan); retrieve clips of the same "
            "action class, video with soundtrack, recorded by other participants in "
            "other kitchens. Relevance is the dataset's verb class and noun class. "
            "Queries come from 6 participants and the corpus from the other 12, so no "
            "query shares a kitchen with a document. Clips are the annotated segments "
            "of 1.5-8 s; clips mostly covered by another, differently labelled action "
            "are excluded. 1,288 queries, 2,708 documents, 136 action classes."
        ),
        reference="https://epic-kitchens.github.io/",
        dataset={"path": _PATH, "revision": _REVISION},
        type="Any2AnyRetrieval",
        category="va2va",
        modalities=["video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        # Extension recordings of EPIC-KITCHENS-100; exact capture dates are not published, so use 2019-2020.
        date=("2019-01-01", "2020-12-31"),
        domains=["Egocentric", "Activity"],
        task_subtypes=["Activity recognition"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=r"""
@article{damen_rescaling_2022,
  author = {Damen, Dima and Doughty, Hazel and Farinella, Giovanni Maria and Furnari, Antonino and Ma, Jian and Kazakos, Evangelos and Moltisanti, Davide and Munro, Jonathan and Perrett, Toby and Price, Will and Wray, Michael},
  journal = {International Journal of Computer Vision (IJCV)},
  title = {Rescaling Egocentric Vision: Collection, Pipeline and Challenges for EPIC-KITCHENS-100},
  volume = {130},
  year = {2022},
}
""",
        prompt={
            "query": "Retrieve videos with sound that show the same kitchen action, performed in another kitchen."
        },
    )
