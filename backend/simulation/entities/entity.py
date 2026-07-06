"""Entité de base : l'état complet d'un individu vivant dans le monde.

``Entity`` est délibérément une classe "mutable" (contrairement à
``Vector2`` et ``DNA``) : c'est l'objet qui vit dans la boucle de
simulation et dont l'état physique (position, vitesse, énergie, âge)
change à chaque pas de temps. L'ADN et le cerveau, eux, restent des
objets immuables ou remplacés en bloc (jamais mutés partiellement de
l'extérieur), pour garder une frontière claire entre "état physique
transitoire" et "identité génétique/comportementale".
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from backend.simulation.brains.brain import Brain
from backend.simulation.genetics.dna import DNA
from backend.simulation.utils.vector2 import Vector2

_id_counter = itertools.count(1)


def _next_entity_id() -> int:
    """Génère un identifiant unique et croissant pour chaque nouvelle entité."""
    return next(_id_counter)


@dataclass(slots=True)
class Entity:
    """Un individu vivant dans le monde de simulation.

    Attributes:
        species: Identifiant de l'espèce (ex: "fish", "predator"). Une
            simple chaîne à ce stade ; pourra être remplacé par un objet
            ``Species`` plus riche quand plusieurs espèces coexisteront.
        position: Position absolue dans le monde continu.
        velocity: Vitesse actuelle.
        acceleration: Accélération actuelle (recalculée chaque pas via
            l'action décidée par le cerveau).
        orientation: Angle d'orientation en radians (utile pour le champ
            de vision et le rendu).
        energy: Énergie actuelle. Atteint 0 => mort par épuisement.
        age: Âge en pas de temps de simulation.
        generation: Numéro de génération (0 pour les individus initiaux).
        dna: Génome de l'entité.
        brain: Cerveau utilisé pour décider des actions.
        parent_ids: Identifiants des parents (0, 1 ou 2 selon le mode de
            reproduction), pour reconstruire l'arbre généalogique.
        entity_id: Identifiant unique auto-généré, utilisé par l'interface
            pour cibler un individu précis (ex: panneau de détails).
        alive: Faux dès que l'entité est marquée pour suppression.
    """

    species: str
    position: Vector2
    dna: DNA
    brain: Brain
    velocity: Vector2 = field(default_factory=Vector2.zero)
    acceleration: Vector2 = field(default_factory=Vector2.zero)
    orientation: float = 0.0
    energy: float = 1.0
    age: int = 0
    generation: int = 0
    parent_ids: tuple[int, ...] = field(default_factory=tuple)
    entity_id: int = field(default_factory=_next_entity_id)
    alive: bool = True

    def is_dead(self) -> bool:
        """Vrai si l'entité doit être retirée du monde (énergie épuisée)."""
        return not self.alive or self.energy <= 0.0
