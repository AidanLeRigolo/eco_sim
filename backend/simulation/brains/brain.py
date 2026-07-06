"""Interface commune à tous les types de cerveau.

C'est la pièce d'architecture la plus importante du projet : elle permet
de faire évoluer le "type d'intelligence" d'une espèce (règles simples,
réseau de neurones, NEAT...) sans jamais toucher au code de l'entité, du
monde ou de la simulation. Tout ce qui entre et sort d'un cerveau passe par
``Observation`` et ``Action``.

Design important : un cerveau ne connaît JAMAIS l'état complet du monde.
Il ne reçoit que ce que l'entité perçoit réellement (cf. module
`perception`, à venir). C'est ce qui garantit que les comportements
observés émergent de contraintes réalistes et non d'une omniscience.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from backend.simulation.utils.vector2 import Vector2


@dataclass(frozen=True, slots=True)
class NeighborInfo:
    """Information perçue à propos d'un voisin (proie, prédateur, congénère).

    Attributes:
        relative_position: Position du voisin relative à l'observateur.
        relative_velocity: Vitesse du voisin relative à l'observateur.
        species_id: Identifiant de l'espèce du voisin.
        is_predator: Vrai si ce voisin est un prédateur pour l'observateur.
    """

    relative_position: Vector2
    relative_velocity: Vector2
    species_id: str
    is_predator: bool


@dataclass(frozen=True, slots=True)
class Observation:
    """Ce qu'une entité perçoit de son environnement à un instant donné.

    Toutes les positions/vitesses sont déjà exprimées relativement à
    l'observateur : un cerveau ne doit jamais avoir à connaître la
    position absolue de l'entité dans le monde.

    Attributes:
        self_energy: Énergie actuelle de l'entité, normalisée dans [0, 1].
        self_age_ratio: Âge de l'entité normalisé par son espérance de vie,
            dans [0, 1] (peut légèrement dépasser 1 si très âgé).
        self_velocity: Vitesse actuelle de l'entité.
        nearby_food: Positions relatives des sources de nourriture perçues.
        neighbors: Voisins perçus (autres entités, prédateurs ou proies).
    """

    self_energy: float
    self_age_ratio: float
    self_velocity: Vector2
    nearby_food: tuple[Vector2, ...] = field(default_factory=tuple)
    neighbors: tuple[NeighborInfo, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class Action:
    """Décision prise par un cerveau pour le pas de temps courant.

    Attributes:
        acceleration_direction: Direction souhaitée de l'accélération,
            normalisée (norme <= 1). La physique appliquera les bornes
            génétiques réelles (accélération max) — le cerveau ne décide
            que de la direction et de l'intensité relative, jamais des
            valeurs physiques absolues.
        acceleration_intensity: Intensité souhaitée dans [0, 1], multipliée
            ensuite par l'accélération maximale génétique de l'entité.
        wants_to_reproduce: Vrai si l'entité tente de se reproduire ce
            pas de temps (soumis ensuite aux règles du module
            `reproduction`, ex: énergie minimale requise).
    """

    acceleration_direction: Vector2
    acceleration_intensity: float = 1.0
    wants_to_reproduce: bool = False


class Brain(ABC):
    """Contrat commun à toute implémentation de cerveau.

    Une implémentation concrète (``RandomBrain``, ``RuleBrain``,
    ``NeuralNetworkBrain``, ``NEATBrain``, ...) doit uniquement savoir
    transformer une ``Observation`` en ``Action``. Elle ne doit jamais
    modifier l'état de l'entité elle-même (pas d'effet de bord) : c'est la
    simulation qui applique l'``Action`` à l'entité via la physique.
    """

    @abstractmethod
    def decide(self, observation: Observation) -> Action:
        """Calcule l'action à effectuer à partir de l'observation courante."""
        raise NotImplementedError

    @abstractmethod
    def clone(self) -> Brain:
        """Retourne une copie indépendante de ce cerveau.

        Nécessaire pour la reproduction : l'enfant doit hériter d'une copie
        du cerveau (éventuellement mutée ensuite), jamais d'une référence
        partagée avec le parent.
        """
        raise NotImplementedError
