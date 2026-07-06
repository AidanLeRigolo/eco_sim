"""Cerveau de référence : décisions entièrement aléatoires.

Ce cerveau n'encode AUCUNE stratégie (pas de "fuir le prédateur", pas de
"aller vers la nourriture"). Il sert de point de départ neutre pour la
génération 0 : toute stratégie observée plus tard dans la simulation devra
émerger de la sélection naturelle appliquée à des variantes de cerveaux
(mutations de paramètres pour ``RuleBrain``, poids pour
``NeuralNetworkBrain``, etc.), jamais de règles écrites à la main ici.
"""

from __future__ import annotations

import random

from backend.simulation.brains.brain import Action, Brain, Observation
from backend.simulation.utils.vector2 import Vector2


class RandomBrain(Brain):
    """Cerveau qui choisit une direction d'accélération uniformément au hasard.

    Attributes:
        reproduction_probability: Probabilité, à chaque décision, de
            "vouloir" se reproduire. Reste un choix aléatoire, pas une
            stratégie — la validité réelle de la reproduction (énergie
            suffisante, etc.) est vérifiée ailleurs.
    """

    def __init__(
        self,
        reproduction_probability: float = 0.01,
        rng: random.Random | None = None,
    ) -> None:
        self._reproduction_probability = reproduction_probability
        self._rng = rng or random.Random()

    def decide(self, observation: Observation) -> Action:
        angle = self._rng.uniform(0.0, 2.0 * 3.14159265358979)
        direction = Vector2.from_angle(angle)
        intensity = self._rng.uniform(0.0, 1.0)
        wants_to_reproduce = self._rng.random() < self._reproduction_probability

        return Action(
            acceleration_direction=direction,
            acceleration_intensity=intensity,
            wants_to_reproduce=wants_to_reproduce,
        )

    def clone(self) -> RandomBrain:
        return RandomBrain(
            reproduction_probability=self._reproduction_probability,
            rng=random.Random(),
        )
