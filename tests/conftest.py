# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

TAXON_HEADER = (
    "taxonID\tdatasetID\tparentNameUsageID\tacceptedNameUsageID\toriginalNameUsageID\t"
    "scientificName\tscientificNameAuthorship\tcanonicalName\tgenericName\tspecificEpithet\t"
    "infraspecificEpithet\ttaxonRank\tnameAccordingTo\tnamePublishedIn\ttaxonomicStatus\t"
    "nomenclaturalStatus\ttaxonRemarks\tkingdom\tphylum\tclass\torder\tfamily\tgenus"
)

DS_COL = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"


def taxon_row(
    key: int,
    parent: int | str,
    canonical: str,
    rank: str,
    status: str = "accepted",
    accepted: int | str = "",
    kingdom: str = "Animalia",
    hierarchy: tuple[str, ...] = ("Chordata", "Aves", "Passeriformes", "Turdidae", "Turdus"),
    authorship: str = "",
) -> str:
    phylum, klass, order, family, genus = hierarchy
    scientific = f"{canonical} {authorship}".strip()
    fields = [
        key,
        DS_COL,
        parent,
        accepted,
        "",
        scientific,
        authorship,
        canonical,
        "",
        "",
        "",
        rank,
        "",
        "",
        status,
        "",
        "",
        kingdom,
        phylum,
        klass,
        order,
        family,
        genus,
    ]
    return "\t".join(str(f) for f in fields)


TAXA = [
    taxon_row(1, "", "Animalia", "kingdom", hierarchy=("", "", "", "", "")),
    taxon_row(44, 1, "Chordata", "phylum", hierarchy=("Chordata", "", "", "", "")),
    taxon_row(212, 44, "Aves", "class", hierarchy=("Chordata", "Aves", "", "", "")),
    taxon_row(
        729, 212, "Passeriformes", "order", hierarchy=("Chordata", "Aves", "Passeriformes", "", "")
    ),
    taxon_row(
        5290,
        729,
        "Turdidae",
        "family",
        hierarchy=("Chordata", "Aves", "Passeriformes", "Turdidae", ""),
    ),
    taxon_row(2490, 5290, "Turdus", "genus"),
    # Regular species, authorship containing quotes (never delimiters in the Backbone).
    taxon_row(2490719, 2490, "Turdus merula", "species", authorship='Linnaeus, 1758 "s.l."'),
    # Intermediate rank that is not kept (unranked) between species and genus.
    taxon_row(900, 2490, "Turdus-group", "unranked"),
    taxon_row(2490700, 900, "Turdus philomelos", "species"),
    # Parent is itself a species: walk up to the genus.
    taxon_row(2490701, 2490719, "Turdus aberrans", "species"),
    # Accepted subspecies, attached to its species in the synonym table.
    taxon_row(6100000, 2490719, "Turdus merula merula", "subspecies"),
    # Synonym and doubtful taxon: excluded from taxa.
    taxon_row(7000000, "", "Merula vulgaris", "species", status="synonym", accepted=2490719),
    taxon_row(7000001, 2490, "Turdus dubius", "species", status="doubtful"),
    # Outside the animal kingdom.
    taxon_row(6, "", "Plantae", "kingdom", kingdom="Plantae", hierarchy=("", "", "", "", "")),
    taxon_row(3000000, 6, "Bellis perennis", "species", kingdom="Plantae"),
]

VERNACULAR = [
    "taxonID\tvernacularName\tlanguage\tcountry\tcountryCode\tsex\tlifeStage\tsource",
    "2490719\tMerle noir\tfr\t\t\t\t\tBelgian Species List",
    "2490719\t  Merle noir  \tfr\t\t\t\t\tCatalogue of Life Checklist",
    "2490719\tCommon Blackbird\ten\t\t\t\t\tThe IUCN Red List of Threatened Species",
    "2490719\tEurasian Blackbird\ten\t\t\t\t\tCatalogue of Life Checklist",
    "2490719\tAmsel\tde\t\t\t\t\tCatalogue of Life Checklist",
    "2490700\tGrive musicienne\tfr\t\t\t\t\tUnknown checklist",
    "2490719\tMerlo\ten\t\t\t\t\tTurdidae",
    "2490700\tSong Thrush\ten\t\t\t\t\t",
    "3000000\tPâquerette\tfr\t\t\t\t\tCatalogue of Life Checklist",
]


def eml(title: str, license_url: str | None, doi: str = "10.15468/xxxxxx") -> str:
    rights = (
        f'<intellectualRights><para>Licence <ulink url="{license_url}">'
        f"<citetitle>x</citetitle></ulink></para></intellectualRights>"
        if license_url
        else ""
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<eml:eml xmlns:eml="eml://ecoinformatics.org/eml-2.1.1" packageId="x" system="http://gbif.org">'
        f"<dataset><alternateIdentifier>{doi}</alternateIdentifier>"
        f"<title>{title}</title>{rights}</dataset></eml:eml>"
    )


DATASETS = {
    DS_COL: eml(
        "Catalogue of Life Checklist", "http://creativecommons.org/licenses/by/4.0/legalcode"
    ),
    "11111111-0000-0000-0000-000000000001": eml(
        "Belgian Species List", "http://creativecommons.org/publicdomain/zero/1.0/legalcode"
    ),
    "11111111-0000-0000-0000-000000000003": eml(
        "Turdidae", "http://creativecommons.org/publicdomain/zero/1.0/legalcode"
    ),
    "11111111-0000-0000-0000-000000000002": eml(
        "The IUCN Red List of Threatened Species",
        "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
    ),
}


@pytest.fixture
def backbone_zip(tmp_path: Path) -> Path:
    path = tmp_path / "backbone.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Taxon.tsv", "\n".join([TAXON_HEADER, *TAXA]) + "\n")
        z.writestr("VernacularName.tsv", "\n".join(VERNACULAR) + "\n")
        for key, xml in DATASETS.items():
            z.writestr(f"dataset/{key}.xml", xml)
    return path
