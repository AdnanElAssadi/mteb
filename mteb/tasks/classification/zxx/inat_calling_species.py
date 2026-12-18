from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

# TODO: replace with the Hugging Face Hub repository id and its commit hash once the dataset is uploaded.
_PATH = "/data/home/niklas/adnan/moeb_runs/audit/fallbacks/depth_cls/dataset/INatCallingSpecies"
_REVISION = "local"


class INatCallingSpeciesImageAudioClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="INatCallingSpeciesImageAudioClassification",
        description=(
            "Species classification of calling animals from one iNaturalist observation: a photo and a sound "
            "recording uploaded by the same observer to the same observation. 2,959 research-grade observations of "
            "75 species of frogs and toads (Anura), crickets, katydids and grasshoppers (Orthoptera) and cicadas "
            "(Cicadidae). Several species are near-identical in photos and separated by their call (e.g. Dryophytes "
            "versicolor and D. chrysoscelis), while photos separate species whose recordings are faint or noisy. The "
            "photo was chosen among the observation's photos by a SigLIP2 zero-shot filter (spectrogram and app "
            "screenshots excluded); in a hand-checked sample about 24% of the chosen photos do not clearly show the "
            "animal (vegetation, water, bark). The sound is the observation's first recording, mono 32 kHz, first "
            "30 s. Train (1,976) and test (983) have no observer in common. Photos and sounds are CC0, CC BY or "
            "CC BY-NC (81% of items non-commercial), with per-item licence and attribution; see the dataset card for "
            "iNaturalist's terms on commercial AI training. Overlap: BioVITA's training metadata contains 1,570 of "
            "the observations, including 531 of the 983 test items (an independent check found no measurable "
            "memorisation on audio; the 164 test items with sound id above 1,870,527 are newer than BioVITA's "
            "cut-off). 879 recordings are also in iNatSounds 2024, 223 of them in the test split of the INatSounds "
            "task."
        ),
        reference="https://www.inaturalist.org/pages/developers",
        dataset={"path": _PATH, "revision": _REVISION},
        type="ImageClassification",
        category="ia2c",
        modalities=["image", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="accuracy",
        date=("2005-04-30", "2026-12-09"),
        domains=["Bioacoustics", "Nature"],
        task_subtypes=["Species Classification"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{inaturalist_inaturalist_2026,
  author = {{iNaturalist contributors}},
  howpublished = {\url{https://www.inaturalist.org}},
  note = {Research-grade observations with open-licence photos and sounds, accessed 2026-12-17},
  title = {{iNaturalist}},
  year = {2026},
}
""",
        prompt="Identify the animal species from the photo and the sound recording of the same observation.",
        is_beta=True,
    )

    input_column_name = ("image", "audio")
    label_column_name: str = "label"
    samples_per_label: int = 16
    n_experiments: int = 5
