"""Système génétique : gènes bornés, ADN, et mutation.

Le choix de conception clé ici : un gène n'est jamais une simple valeur
flottante libre. Chaque gène connaît ses bornes biologiques (``min_value``/
``max_value``) et son "taux de mutation" propre. Cela permet :

- d'empêcher des mutations absurdes (ex: vitesse maximale négative) ;
- de faire évoluer différents gènes à des rythmes différents, comme dans
  la nature (certains traits sont plus conservés que d'autres) ;
- de garder toute la logique de mutation à un seul endroit, réutilisable
  pour n'importe quelle espèce future (poissons, prédateurs, méduses...).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterator


@dataclass(frozen=True, slots=True)
class Gene:
    """Un gène unique : une valeur flottante bornée avec sa propre volatilité.

    Attributes:
        name: Identifiant du gène (ex: "max_speed", "vision_range").
        value: Valeur actuelle du gène.
        min_value: Borne inférieure biologiquement valide.
        max_value: Borne supérieure biologiquement valide.
        mutation_rate: Probabilité qu'une mutation affecte ce gène lors
            d'une reproduction (entre 0 et 1).
        mutation_strength: Amplitude relative d'une mutation quand elle a
            lieu, exprimée comme une fraction de l'étendue (max - min).
    """

    name: str
    value: float
    min_value: float
    max_value: float
    mutation_rate: float = 0.1
    mutation_strength: float = 0.1

    def __post_init__(self) -> None:
        if self.min_value > self.max_value:
            raise ValueError(
                f"Gène '{self.name}': min_value ({self.min_value}) > "
                f"max_value ({self.max_value})."
            )
        if not (self.min_value <= self.value <= self.max_value):
            raise ValueError(
                f"Gène '{self.name}': value ({self.value}) hors bornes "
                f"[{self.min_value}, {self.max_value}]."
            )
        if not (0.0 <= self.mutation_rate <= 1.0):
            raise ValueError(
                f"Gène '{self.name}': mutation_rate doit être entre 0 et 1."
            )

    def mutate(self, rng: random.Random) -> Gene:
        """Retourne une copie éventuellement mutée de ce gène.

        La mutation ne se déclenche qu'avec une probabilité
        ``mutation_rate``. Quand elle se déclenche, on ajoute un bruit
        gaussien centré sur 0, dont l'écart-type est proportionnel à
        l'étendue du gène et à ``mutation_strength``. La valeur résultante
        est toujours re-bornée à ``[min_value, max_value]``.
        """
        if rng.random() > self.mutation_rate:
            return self

        span = self.max_value - self.min_value
        noise = rng.gauss(0.0, span * self.mutation_strength) if span > 0 else 0.0
        mutated_value = min(max(self.value + noise, self.min_value), self.max_value)

        return Gene(
            name=self.name,
            value=mutated_value,
            min_value=self.min_value,
            max_value=self.max_value,
            mutation_rate=self.mutation_rate,
            mutation_strength=self.mutation_strength,
        )


@dataclass(frozen=True, slots=True)
class DNA:
    """Génome complet d'un individu : une collection de gènes nommés.

    L'ADN est immuable. La reproduction et la mutation produisent toujours
    un nouvel objet ``DNA``, jamais une modification en place — important
    pour pouvoir comparer parent/enfant dans l'historique généalogique.
    """

    genes: dict[str, Gene] = field(default_factory=dict)

    def __getitem__(self, gene_name: str) -> float:
        """Raccourci pour lire la valeur d'un gène : ``dna["max_speed"]``."""
        return self.genes[gene_name].value

    def __iter__(self) -> Iterator[Gene]:
        return iter(self.genes.values())

    def __contains__(self, gene_name: str) -> bool:
        return gene_name in self.genes

    def with_gene(self, gene: Gene) -> DNA:
        """Retourne une nouvelle DNA avec ``gene`` ajouté ou remplacé."""
        new_genes = dict(self.genes)
        new_genes[gene.name] = gene
        return DNA(genes=new_genes)

    def mutate(self, rng: random.Random | None = None) -> DNA:
        """Retourne une nouvelle DNA où chaque gène a pu muter indépendamment."""
        rng = rng or random.Random()
        mutated = {name: gene.mutate(rng) for name, gene in self.genes.items()}
        return DNA(genes=mutated)

    @staticmethod
    def crossover(parent_a: DNA, parent_b: DNA, rng: random.Random | None = None) -> DNA:
        """Combine deux génomes parents en un génome enfant.

        Pour chaque gène présent chez les deux parents, l'enfant hérite
        aléatoirement de la version de l'un ou l'autre parent (crossover
        uniforme). C'est volontairement simple à ce stade : des stratégies
        plus fines (crossover pondéré par la fitness, moyenne pondérée...)
        pourront être ajoutées dans le module `reproduction` sans changer
        cette structure de données.
        """
        rng = rng or random.Random()
        if set(parent_a.genes) != set(parent_b.genes):
            raise ValueError(
                "Les deux parents doivent posséder exactement les mêmes gènes "
                "pour un crossover (même espèce attendue)."
            )

        child_genes = {
            name: (parent_a.genes[name] if rng.random() < 0.5 else parent_b.genes[name])
            for name in parent_a.genes
        }
        return DNA(genes=child_genes)
