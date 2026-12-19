from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_BIBTEX = r"""
@inproceedings{tonja_afri-mcqa_2026,
  author = {Tonja, Atnafu Lambebo and Anand, Srija and Villa-Cueva, Emilio and Azime, Israel Abebe and Alabi, Jesujoba Oluwadara and Mohamed, Muhidin A. and Yadeta, Debela Desalegn and Abadi, Negasi Haile and Oppong, Abigail and Obiefuna, Nnaemeka Casmir and Abdulmumin, Idris and Etori, Naome A and Wairagala, Eric Peter and Tshinu, Kanda Patrick and Emmanuel, Imanigirimbabazi and Malema, Gabofetswe and Aji, Alham Fikri and Adelani, David Ifeoluwa and Solorio, Thamar},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages = {40249--40282},
  title = {{Afri-MCQA}: Multimodal Cultural Question Answering for {African} Languages},
  url = {https://aclanthology.org/2026.acl-long.1869/},
  year = {2026},
}
"""


class AfriMCQAIT2AReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQAIT2AReranking",
        description=(
            "Afri-MCQA image+text-to-audio multiple-choice question answering. Given a photograph "
            "taken by a native speaker from one of 14 African language communities and a written "
            "question about it, rank the four spoken answer options; the correct one is relevant. "
            "Questions and options were written by the annotators without LLMs, and the options were "
            "recorded by the same annotators in African-accented English. Uses the official dev split "
            "(the only split with labelled answers), restricted to self-made photographs and to items "
            "with all four option recordings."
        ),
        reference="https://arxiv.org/abs/2601.05699",
        dataset={
            # PLACEHOLDER: the dataset is not on the Hugging Face Hub yet
            "path": "PLACEHOLDER/AfriMCQA-IT2A",
            "revision": "PLACEHOLDER",
        },
        type="Any2AnyReranking",
        category="it2a",
        modalities=["image", "text", "audio"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-01-01", "2026-01-15"),
        domains=["Scene", "Spoken"],
        task_subtypes=["Question answering"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Given a photograph and a question about it, retrieve the spoken answer."
        },
    )
