from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

# PLACEHOLDER: not yet on the Hub. Replace each path with the uploaded repo id and each
# revision with the commit hash of the upload. The `reference` URLs follow the path.
_I2VA_DATASET = {
    "path": "mteb/CommonsSpeciesI2VARetrieval",
    "revision": "0000000000000000000000000000000000000000",
}
_VA2I_DATASET = {
    "path": "mteb/CommonsSpeciesVA2IRetrieval",
    "revision": "0000000000000000000000000000000000000000",
}


def _soundtrack(audible: str, effects: str) -> str:
    return (
        "Every video comes with its natural soundtrack, the original sound of the same "
        "30 seconds; soundtracks with narration, added music or silence were excluded. "
        "The task measures retrieval of real videos with their real soundtracks, and "
        "that sound is mostly ambient (wind, water, traffic, other animals): a BirdNET "
        f"estimate (birds only) finds the labelled species audible in only {audible} "
        "Every evaluated audio-visual model scores lower with the "
        "soundtrack than on the same videos without sound (change in nDCG@10, 95% "
        f"interval over species): {effects}. "
    )


_SOURCE = (
    "Photos and videos come from Wikimedia Commons and are linked to a species by "
    "Wikidata statements (image P18, video P10). A query and its targets are always "
    "different files by different authors and uploaders. Videos are amateur and "
    "institutional field recordings, cut to the centred 30 seconds and re-encoded to "
    "360p H.264 at 15 fps; audio is 16 kHz mono. Files with burned-in species names, "
    "museum specimens, drawings, laboratory footage, near-duplicates and files whose "
    "own description or categories contradict the species label were removed. Every "
    "file keeps its own licence (CC BY, CC BY-SA, CC0 or public domain); the dataset "
    "card lists the author, licence and modifications of each file."
)


class CommonsSpeciesI2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesI2VARetrieval",
        description=(
            "Image to video+audio species retrieval. The query is a photograph of a "
            "species; retrieve the field videos that show the same species. Relevance "
            "is defined at species level, so other species of the same genus or "
            "family are hard negatives. "
            + _soundtrack(
                "about 21% of the videos (38 of 177).",
                "ebind-full -0.030 [-0.054, -0.007], LanguageBind_Omni -0.085 "
                "[-0.140, -0.035], jina-embeddings-v5-omni-nano -0.193 [-0.254, -0.134]",
            )
            + _SOURCE
        ),
        reference=f"https://huggingface.co/datasets/{_I2VA_DATASET['path']}",
        dataset=_I2VA_DATASET,
        type="Any2AnyRetrieval",
        category="i2va",
        modalities=["image", "video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("1992-01-01", "2026-12-06"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=None,
        prompt={
            "query": "Retrieve videos with sound that show the same species as the photograph."
        },
    )


class CommonsSpeciesVA2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesVA2IRetrieval",
        description=(
            "Video+audio to image species retrieval, the reverse direction of "
            "CommonsSpeciesI2VARetrieval over the same media. The query is a field "
            "video of a species; retrieve the photographs that show the same species. "
            + _soundtrack(
                "about 24% of the query videos (36 of 152).",
                "ebind-full -0.021 [-0.038, -0.004], LanguageBind_Omni -0.130 "
                "[-0.167, -0.095], jina-embeddings-v5-omni-nano -0.108 [-0.147, -0.070]",
            )
            + _SOURCE
        ),
        reference=f"https://huggingface.co/datasets/{_VA2I_DATASET['path']}",
        dataset=_VA2I_DATASET,
        type="Any2AnyRetrieval",
        category="va2i",
        modalities=["video", "audio", "image"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("1983-04-01", "2026-12-06"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=None,
        prompt={
            "query": "Retrieve photographs that show the same species as the video with sound."
        },
    )
