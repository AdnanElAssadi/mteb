from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

# TODO: replace the local path with the hub path and revision once the dataset is uploaded.
_PATH = "/data/home/niklas/adnan/moeb_runs/audit/fallbacks/depth_cls/dataset/CMAObjectCulture"
_REVISION = "local"


class CMAObjectCultureImageTextClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="CMAObjectCultureImageTextClassification",
        description=(
            "Classify where a museum object was made (15 regions: China, Japan, Korea, India, Iran, "
            "Egypt, Greece, Italy, France, Spain, Germany, England, United States, Mexico/Mesoamerica, "
            "Peru) from the museum's photograph of the object and its catalogue title and technique "
            "(e.g. 'Lace Edging; Linen: needle lace (point de gaze)'). 5,520 decorative-art and "
            "three-dimensional objects (ceramics, metalwork, textiles, sculpture, arms and armor, "
            "jewelry, glass and others) from the Cleveland Museum of Art Open Access collection; every "
            "image and record is CC0. The region is the museum's culture attribution; objects attributed to two "
            "countries and Native North American objects are excluded. Region names and "
            "demonyms in the text are replaced by '[place]'; at most five objects share a title within "
            "a region; objects of one accession lot or with identical title, technique and culture, or "
            "from one named series, are kept in the same split; no photo and no text occurs twice. "
            "Train 3,725, test 1,795."
        ),
        reference="https://openaccess-api.clevelandart.org/",
        dataset={"path": _PATH, "revision": _REVISION},
        type="ImageClassification",
        category="it2c",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("1914-01-01", "2026-12-17"),
        domains=["Encyclopaedic", "Written"],
        task_subtypes=["Object recognition"],
        license="cc0-1.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{cleveland_open-access_2019,
  author = {{The Cleveland Museum of Art}},
  howpublished = {\url{https://github.com/ClevelandMuseumArt/openaccess}},
  title = {Cleveland Museum of Art Open Access},
  year = {2019},
}
""",
        prompt="Classify the region where this museum object was made, from its photograph and its catalogue title and technique.",
        is_beta=True,
    )

    input_column_name = ("image", "text")
    label_column_name: str = "label"
    # all train items (the largest region has 359), so one experiment suffices
    samples_per_label: int = 400
    n_experiments: int = 1
