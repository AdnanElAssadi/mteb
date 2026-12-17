from collections.abc import Sequence

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class CIRCOIT2IRetrieval(AbsTaskRetrieval):
    # mAP@25 and mAP@50 match the official CIRCO metric exactly (every query has at most 14 ground truths).
    k_values: Sequence[int] = (1, 3, 5, 10, 20, 25, 50, 100, 1000)

    metadata = TaskMetadata(
        name="CIRCOIT2IRetrieval",
        description=(
            "CIRCO (Composed Image Retrieval on Common Objects in context), validation split. The query is a photo "
            "from the COCO 2017 unlabeled set plus a human-written relative caption describing how the wanted photo "
            "differs from it; the corpus is the full COCO 2017 unlabeled set (123,403 Flickr photos). Each query has "
            "several hand-checked ground truths (4.2 on average). Only the validation split has public ground truth. "
            "Images are the original COCO JPEG files, unmodified; every image keeps its own Creative Commons licence "
            "(recorded per image with its Flickr source in the dataset's attribution file); the annotations are "
            "CC BY-NC 4.0."
        ),
        reference="https://github.com/miccunifi/CIRCO",
        dataset={
            # PLACEHOLDER: not yet uploaded to the Hugging Face Hub.
            "path": "PLACEHOLDER/CIRCOIT2IRetrieval",
            "revision": "PLACEHOLDER",
        },
        type="Any2AnyRetrieval",
        category="it2i",
        modalities=["image", "text"],
        eval_splits=["validation"],
        eval_langs=["eng-Latn"],
        main_score="map_at_25",
        date=("2013-01-01", "2023-03-27"),
        domains=["Scene"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-nc-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{baldrati_zero-shot_2023,
  author = {Baldrati, Alberto and Agnolucci, Lorenzo and Bertini, Marco and Del Bimbo, Alberto},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages = {15338--15347},
  title = {Zero-Shot Composed Image Retrieval with Textual Inversion},
  year = {2023},
}
""",
        prompt={
            "query": "Retrieve a photo that matches the given photo after applying the described modification."
        },
    )
