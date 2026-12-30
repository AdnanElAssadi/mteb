from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

if TYPE_CHECKING:
    from datasets import Dataset


class VoxPopuliAccentID(AbsTaskClassification):
    metadata = TaskMetadata(
        name="VoxPopuliAccentID",
        description="Classification of English speech samples into one of 15 non-native accents from European Parliament recordings. This is a stratified subsampled version of the original VoxPopuli dataset.",
        reference="https://huggingface.co/datasets/facebook/voxpopuli",
        dataset={
            "path": "mteb/voxpopuli-accent-mini",
            "revision": "5ea6ce48d0de6db179cb7debf0d6813faa495a33",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["train"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2009-01-01", "2020-12-31"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Accent identification"],
        license="cc0-1.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{wang_voxpopuli_2021,
  address = {Online},
  author = {Wang, Changhan  and
Riviere, Morgane  and
Lee, Ann  and
Wu, Anne  and
Talnikar, Chaitanya  and
Haziza, Daniel  and
Williamson, Mary  and
Pino, Juan  and
Dupoux, Emmanuel},
  booktitle = {Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)},
  doi = {10.18653/v1/2021.acl-long.80},
  editor = {Zong, Chengqing  and
Xia, Fei  and
Li, Wenjie  and
Navigli, Roberto},
  month = aug,
  pages = {993--1003},
  publisher = {Association for Computational Linguistics},
  title = {{V}ox{P}opuli: A Large-Scale Multilingual Speech Corpus for Representation Learning, Semi-Supervised Learning and Interpretation},
  url = {https://aclanthology.org/2021.acl-long.80/},
  year = {2021},
}
""",
        superseded_by="VoxPopuliAccentID.v2",
    )

    input_column_name: str = "audio"
    label_column_name: str = "accent"

    is_cross_validation: bool = True

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        import numpy as np
        from datasets import DatasetDict

        test_ds = self.dataset["test"]

        def is_valid_audio(example: dict[str, Any]) -> bool:
            try:
                audio_arr = example["audio"]["array"]
            except RuntimeError:  # torchcodec can't decode an empty clip
                return False
            # require at least 500 samples (so that Kaldi fbank(window_size=400) won't fail)
            if (audio_arr is None) or (len(audio_arr) < 500):
                return False
            return not (np.isnan(audio_arr).any() or np.isinf(audio_arr).any())

        filtered_test = test_ds.filter(is_valid_audio, num_proc=num_proc)

        # Create a new DatasetDict that has both "train" and "test" = filtered_test
        self.dataset = DatasetDict(
            {
                "train": filtered_test,
                "test": filtered_test,
            }
        )


class VoxPopuliAccentIDV2(VoxPopuliAccentID):
    metadata = TaskMetadata(
        name="VoxPopuliAccentID.v2",
        description="Classification of English speech samples into one of 12 non-native accents from European Parliament recordings. This is a stratified subsampled version of the original VoxPopuli dataset. Unlike the previous version, no speaker is in both the train and test split. Accents with fewer than six speakers (Croatian, Lithuanian and Slovenian) are removed.",
        reference="https://huggingface.co/datasets/facebook/voxpopuli",
        dataset={
            "path": "mteb/voxpopuli-accent-mini",
            "revision": "5ea6ce48d0de6db179cb7debf0d6813faa495a33",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="f1",
        date=("2009-01-01", "2020-12-31"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Accent identification"],
        license="cc0-1.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{wang_voxpopuli_2021,
  address = {Online},
  author = {Wang, Changhan  and
Riviere, Morgane  and
Lee, Ann  and
Wu, Anne  and
Talnikar, Chaitanya  and
Haziza, Daniel  and
Williamson, Mary  and
Pino, Juan  and
Dupoux, Emmanuel},
  booktitle = {Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)},
  doi = {10.18653/v1/2021.acl-long.80},
  editor = {Zong, Chengqing  and
Xia, Fei  and
Li, Wenjie  and
Navigli, Roberto},
  month = aug,
  pages = {993--1003},
  publisher = {Association for Computational Linguistics},
  title = {{V}ox{P}opuli: A Large-Scale Multilingual Speech Corpus for Representation Learning, Semi-Supervised Learning and Interpretation},
  url = {https://aclanthology.org/2021.acl-long.80/},
  year = {2021},
}
""",
        adapted_from=["VoxPopuliAccentID"],
    )

    is_cross_validation: bool = False

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        from datasets import DatasetDict
        from sklearn.model_selection import train_test_split

        super().dataset_transform(num_proc=num_proc, **kwargs)
        ds = self.dataset["test"]

        # each speaker has a single accent
        accents = dict(sorted(zip(ds["speaker_id"], ds["accent"], strict=True)))
        speakers_per_accent = Counter(accents.values())
        speakers = [s for s, a in accents.items() if speakers_per_accent[a] >= 6]
        train_speakers, test_speakers = train_test_split(
            speakers,
            test_size=0.5,
            stratify=[accents[s] for s in speakers],
            random_state=self.seed,
        )

        def select_speakers(selected: list[str]) -> Dataset:
            return ds.select(
                [i for i, s in enumerate(ds["speaker_id"]) if s in selected]
            )

        self.dataset = DatasetDict(
            {
                "train": select_speakers(train_speakers),
                "test": select_speakers(test_speakers),
            }
        )
