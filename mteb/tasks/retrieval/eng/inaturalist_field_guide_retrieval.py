from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class INaturalistFieldGuideAT2ITRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="INaturalistFieldGuideAT2ITRetrieval",
        description=(
            "Field-guide lookup from a wildlife sound. Each query is a research-grade iNaturalist "
            "observation that was identified from a sound: the observer's recording (first 30 s) together "
            "with the place name and the observer's own written notes, in which the names of the species and "
            "its genus are masked. The corpus holds one field-guide entry per species (4,217 birds, frogs, "
            "insects and mammals): an openly licensed iNaturalist taxon photo together with the English "
            "Wikipedia summary shown on the iNaturalist taxon page. The relevant entry is the community-"
            "verified species of the observation. All queries were posted after 11 June 2025, later than the "
            "newest iNaturalist observation in the BioVITA training data. Every recording, photo and note "
            "carries its own Creative Commons licence (CC0, BY, BY-SA, BY-NC or BY-NC-SA); licence and "
            "attribution of each item are in the dataset's metadata config."
        ),
        reference="https://www.inaturalist.org/",
        dataset={
            # PLACEHOLDER: the dataset is not on the Hugging Face Hub yet
            "path": "PLACEHOLDER/INaturalistFieldGuideAT2IT",
            "revision": "PLACEHOLDER",
        },
        type="Any2AnyRetrieval",
        category="at2it",
        modalities=["audio", "image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2025-06-11", "2026-12-17"),
        domains=["Bioacoustics", "Nature", "Encyclopaedic", "Social", "Written"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation="",
        prompt={
            "query": "Given a wildlife sound recording with the recordist's place and notes, retrieve the field-guide entry of the species that is heard."
        },
    )
