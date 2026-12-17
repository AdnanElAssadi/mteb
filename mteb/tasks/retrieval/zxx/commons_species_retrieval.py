from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

# TODO: replace the local paths with the hub paths and revisions once the datasets are uploaded.
_ROOT = "/data/home/niklas/adnan/moeb_runs/audit/build_species/dataset"
_REVISION = "local"

_REFERENCE = "https://commons.wikimedia.org/wiki/Commons:Welcome"
_BIBTEX = r"""
@article{vrandecic_wikidata_2014,
  author = {Vrande{\v{c}}i{\'c}, Denny and Kr{\"o}tzsch, Markus},
  doi = {10.1145/2629489},
  journal = {Communications of the ACM},
  number = {10},
  pages = {78--85},
  title = {Wikidata: A Free Collaborative Knowledgebase},
  volume = {57},
  year = {2014},
}
"""
_SOURCE = (
    "Media come from Wikimedia Commons and are linked to a species by Wikidata statements "
    "(image P18, video P10, audio P51 of a taxon item of rank species). Query and target of "
    "a pair are always different files by different authors and uploaders. Videos are "
    "amateur and institutional field recordings, cut to the centred 30 seconds and "
    "re-encoded to 360p H.264 at 15 fps; audio is 16 kHz mono. Files with burned-in "
    "species names, museum specimens, drawings, laboratory footage and near-duplicates "
    "were removed, and soundtracks with narration, added music or silence are never "
    "used as audio; see the dataset card for every filter, the per-file licence and "
    "attribution table and the known limitations. "
)


class CommonsSpeciesI2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesI2VARetrieval",
        description=(
            "Image to video+audio species retrieval. The query is a photograph of a "
            "species; retrieve the field videos (with their natural soundtrack) that "
            "show the same species. Relevance is defined at species level, so other "
            "species of the same genus or family are hard negatives. " + _SOURCE
        ),
        reference=_REFERENCE,
        dataset={"path": f"{_ROOT}/CommonsSpeciesI2VA", "revision": _REVISION},
        type="Any2AnyRetrieval",
        category="i2va",
        modalities=["image", "video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2004-01-01", "2026-12-17"),
        domains=["Nature", "Encyclopaedic"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=_BIBTEX,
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
            "video with its natural soundtrack; retrieve the photographs that show "
            "the same species. " + _SOURCE
        ),
        reference=_REFERENCE,
        dataset={"path": f"{_ROOT}/CommonsSpeciesVA2I", "revision": _REVISION},
        type="Any2AnyRetrieval",
        category="va2i",
        modalities=["video", "audio", "image"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2004-01-01", "2026-12-17"),
        domains=["Nature", "Encyclopaedic"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Retrieve photographs that show the same species as the video with sound."
        },
    )


class CommonsSpeciesA2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesA2VRetrieval",
        description=(
            "Audio to video species retrieval across different recordings. The query "
            "is a sound recording of a species (its call, song or stridulation); "
            "retrieve the silent videos that show the same species. The sound "
            "recording and the video are different recordings by different authors, "
            "and the videos carry no soundtrack, so the task cannot be solved by "
            "matching audio to audio. " + _SOURCE
        ),
        reference=_REFERENCE,
        dataset={"path": f"{_ROOT}/CommonsSpeciesA2V", "revision": _REVISION},
        type="Any2AnyRetrieval",
        category="a2v",
        modalities=["audio", "video"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2004-01-01", "2026-12-17"),
        domains=["Nature", "Bioacoustics", "Encyclopaedic"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Retrieve videos of the species that makes the sound in this recording."
        },
    )


class CommonsSpeciesV2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesV2ARetrieval",
        description=(
            "Video to audio species retrieval across different recordings, the "
            "reverse direction of CommonsSpeciesA2VRetrieval. The query is a silent "
            "video of a species; retrieve the sound recordings (call, song or "
            "stridulation) of the same species. The video and the sound recording "
            "are different recordings by different authors. " + _SOURCE
        ),
        reference=_REFERENCE,
        dataset={"path": f"{_ROOT}/CommonsSpeciesV2A", "revision": _REVISION},
        type="Any2AnyRetrieval",
        category="v2a",
        modalities=["video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2004-01-01", "2026-12-17"),
        domains=["Nature", "Bioacoustics", "Encyclopaedic"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Retrieve sound recordings of the species shown in this video."
        },
    )
