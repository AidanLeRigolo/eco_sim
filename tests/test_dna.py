"""Tests unitaires pour Gene et DNA."""

from __future__ import annotations

import random

import pytest

from backend.simulation.genetics.dna import DNA, Gene


def test_gene_rejects_value_out_of_bounds() -> None:
    with pytest.raises(ValueError):
        Gene(name="speed", value=15, min_value=0, max_value=10)


def test_gene_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError):
        Gene(name="speed", value=5, min_value=10, max_value=0)


def test_gene_rejects_invalid_mutation_rate() -> None:
    with pytest.raises(ValueError):
        Gene(name="speed", value=5, min_value=0, max_value=10, mutation_rate=1.5)


def test_gene_mutation_never_exceeds_bounds() -> None:
    rng = random.Random(42)
    gene = Gene(
        name="speed",
        value=5,
        min_value=0,
        max_value=10,
        mutation_rate=1.0,  # toujours muter, pour stresser les bornes
        mutation_strength=5.0,  # bruit énorme volontairement
    )
    for _ in range(1000):
        gene = gene.mutate(rng)
        assert gene.min_value <= gene.value <= gene.max_value


def test_gene_no_mutation_when_rate_zero() -> None:
    rng = random.Random(0)
    gene = Gene(name="speed", value=5, min_value=0, max_value=10, mutation_rate=0.0)
    mutated = gene.mutate(rng)
    assert mutated.value == gene.value


def test_dna_getitem_reads_gene_value() -> None:
    dna = DNA(genes={"speed": Gene("speed", 7.0, 0, 10)})
    assert dna["speed"] == 7.0


def test_dna_with_gene_returns_new_instance() -> None:
    dna = DNA(genes={"speed": Gene("speed", 7.0, 0, 10)})
    new_gene = Gene("vision", 3.0, 0, 5)
    updated = dna.with_gene(new_gene)

    assert "vision" not in dna
    assert "vision" in updated
    assert updated["speed"] == 7.0


def test_dna_mutate_preserves_gene_names() -> None:
    rng = random.Random(1)
    dna = DNA(
        genes={
            "speed": Gene("speed", 5.0, 0, 10, mutation_rate=1.0),
            "vision": Gene("vision", 3.0, 0, 5, mutation_rate=1.0),
        }
    )
    mutated = dna.mutate(rng)
    assert set(mutated.genes) == set(dna.genes)


def test_crossover_child_inherits_from_either_parent() -> None:
    rng = random.Random(7)
    parent_a = DNA(genes={"speed": Gene("speed", 2.0, 0, 10)})
    parent_b = DNA(genes={"speed": Gene("speed", 8.0, 0, 10)})

    child = DNA.crossover(parent_a, parent_b, rng)

    assert child["speed"] in (2.0, 8.0)


def test_crossover_requires_matching_genes() -> None:
    parent_a = DNA(genes={"speed": Gene("speed", 2.0, 0, 10)})
    parent_b = DNA(genes={"vision": Gene("vision", 2.0, 0, 10)})

    with pytest.raises(ValueError):
        DNA.crossover(parent_a, parent_b)
