from __future__ import annotations

from typing import Any

from datasets import load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

# PLACEHOLDER: the dataset is not on the Hub yet. Replace path and revision after upload.
_DATASET = {
    "path": "PLACEHOLDER/avcaps-open-composed",
    "revision": "PLACEHOLDER",
}


class AVCapsOpenAT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVCapsOpenAT2VRetrieval",
        description=(
            "Composed audio + text to video retrieval on openly licensed home videos. Clips come "
            "from AVCaps (VidOR videos drawn from YFCC100M); only clips whose Flickr page shows CC BY, "
            "CC BY-SA, CC BY-NC or CC BY-NC-SA are used, and every clip is cut to its first 30 seconds "
            "so that durations carry no signal. The query is the clip's soundtrack together with a "
            "crowdsourced caption written by an annotator who watched the clip without sound; the "
            "target is the silent video of the same clip among all clips. The sound and the visual "
            "caption are complementary: neither alone retrieves the video as well as both together."
        ),
        reference="https://ieeexplore.ieee.org/document/11029114/",
        dataset=_DATASET,
        type="Any2AnyRetrieval",
        category="at2v",
        modalities=["audio", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2004-01-01", "2014-12-31"),
        domains=["Web", "AudioScene", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        prompt={
            "query": "Retrieve the silent video that matches this sound and the description of what is seen."
        },
        bibtex_citation=r"""
@article{sudarsanam_avcaps_2025,
  author = {Sudarsanam, Parthasaarathy and Martin-Morato, Irene and Hakala, Aapo and Virtanen, Tuomas},
  journal = {IEEE Open Journal of Signal Processing},
  pages = {691--704},
  title = {{AVCaps}: An Audio-Visual Dataset with Modality-Specific Captions},
  volume = {6},
  year = {2025},
}
""",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        split = self.metadata.eval_splits[0]
        path, revision = (
            self.metadata.dataset["path"],
            self.metadata.dataset["revision"],
        )
        media = load_dataset(path, "media", revision=revision, split=split)
        captions = load_dataset(path, "captions", revision=revision, split=split)
        caption_of = dict(zip(captions["id"], captions["visual_caption"], strict=True))
        clip_ids = media["id"]
        query_ids = [f"q{clip_id}" for clip_id in clip_ids]
        queries = (
            media.select_columns(["id", "audio"])
            .remove_columns("id")
            .add_column("id", query_ids)
            .add_column("text", [caption_of[clip_id] for clip_id in clip_ids])
        )
        corpus = media.select_columns(["id", "video"])
        relevant_docs = {
            qid: {clip_id: 1} for qid, clip_id in zip(query_ids, clip_ids, strict=True)
        }
        self.dataset = {
            "default": {
                split: RetrievalSplitData(
                    queries=queries,
                    corpus=corpus,
                    relevant_docs=relevant_docs,
                    top_ranked=None,
                )
            }
        }
        self.data_loaded = True
