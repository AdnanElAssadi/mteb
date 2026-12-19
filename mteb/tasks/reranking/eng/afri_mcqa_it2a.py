from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_BIBTEX = r"""
@inproceedings{tonja_afri-mcqa_2026,
  address = {San Diego, California, United States},
  author = {Tonja, Atnafu Lambebo and Anand, Srija and Villa-Cueva, Emilio and Azime, Israel Abebe and Alabi, Jesujoba Oluwadara and Mohamed, Muhidin A. and Yadeta, Debela Desalegn and Abadi, Negasi Haile and Oppong, Abigail and Obiefuna, Nnaemeka Casmir and Abdulmumin, Idris and Etori, Naome A and Wairagala, Eric Peter and Tshinu, Kanda Patrick and Emmanuel, Imanigirimbabazi and Malema, Gabofetswe and Aji, Alham Fikri and Adelani, David Ifeoluwa and Solorio, Thamar},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2026.acl-long.1869},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-390-6},
  month = jul,
  pages = {40249--40282},
  publisher = {Association for Computational Linguistics},
  title = {Afri-{MCQA}: Multimodal Cultural Question Answering for {A}frican Languages},
  url = {https://aclanthology.org/2026.acl-long.1869/},
  year = {2026},
}
"""


class AfriMCQAIT2AReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQAIT2AReranking",
        description=(
            "Measures whether a model can find the spoken answer to a question about a "
            "photograph. Given a photograph from one of 14 African language communities "
            "and a written English question about it, the model ranks the question's four "
            "answer options as recorded in English by the annotators. Built from the "
            "Afri-MCQA dev split."
        ),
        reference="https://aclanthology.org/2026.acl-long.1869/",
        dataset={
            "path": "mteb/AfriMCQAIT2AReranking",
            "revision": "PLACEHOLDER",
        },
        type="Any2AnyReranking",
        category="it2a",
        modalities=["image", "text", "audio"],
        eval_splits=["dev"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-01-01", "2026-01-12"),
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
