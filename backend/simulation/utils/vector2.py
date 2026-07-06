"""Vecteur 2D immuable utilisé pour la position, la vitesse et l'accélération.

Toutes les opérations retournent un nouveau ``Vector2`` : les instances ne
sont jamais modifiées en place, ce qui évite des bugs subtils lorsque le
même vecteur est référencé à plusieurs endroits (ex: position partagée
entre l'entité et son historique).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Vector2:
    """Vecteur 2D à composantes flottantes.

    Attributes:
        x: Composante horizontale.
        y: Composante verticale.
    """

    x: float
    y: float

    # ------------------------------------------------------------------
    # Opérateurs arithmétiques
    # ------------------------------------------------------------------

    def __add__(self, other: Vector2) -> Vector2:
        return Vector2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vector2) -> Vector2:
        return Vector2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vector2:
        return Vector2(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> Vector2:
        if scalar == 0:
            raise ZeroDivisionError("Division d'un Vector2 par zéro.")
        return Vector2(self.x / scalar, self.y / scalar)

    def __neg__(self) -> Vector2:
        return Vector2(-self.x, -self.y)

    # ------------------------------------------------------------------
    # Propriétés géométriques
    # ------------------------------------------------------------------

    def length(self) -> float:
        """Norme euclidienne du vecteur."""
        return math.hypot(self.x, self.y)

    def length_squared(self) -> float:
        """Norme au carré (évite un ``sqrt`` quand seule la comparaison compte)."""
        return self.x * self.x + self.y * self.y

    def normalized(self) -> Vector2:
        """Retourne un vecteur de norme 1 dans la même direction.

        Retourne ``Vector2(0, 0)`` si le vecteur est nul, pour éviter une
        division par zéro dans les calculs de direction (ex: vitesse à
        l'arrêt).
        """
        length = self.length()
        if length == 0:
            return Vector2(0.0, 0.0)
        return self / length

    def clamped(self, max_length: float) -> Vector2:
        """Retourne le vecteur tronqué à ``max_length`` s'il est plus long.

        Utilisé pour plafonner la vitesse ou l'accélération d'une entité
        selon ses gènes (ex: vitesse maximale génétique).
        """
        if max_length < 0:
            raise ValueError("max_length doit être positif ou nul.")
        current_length = self.length()
        if current_length <= max_length or current_length == 0:
            return self
        return self * (max_length / current_length)

    def distance_to(self, other: Vector2) -> float:
        """Distance euclidienne vers un autre point."""
        return (self - other).length()

    def distance_squared_to(self, other: Vector2) -> float:
        """Distance au carré vers un autre point (utile pour trier/filtrer)."""
        return (self - other).length_squared()

    def angle(self) -> float:
        """Angle du vecteur en radians, dans ``]-pi, pi]``."""
        return math.atan2(self.y, self.x)

    def dot(self, other: Vector2) -> float:
        """Produit scalaire avec un autre vecteur."""
        return self.x * other.x + self.y * other.y

    @staticmethod
    def from_angle(angle: float, length: float = 1.0) -> Vector2:
        """Construit un vecteur à partir d'un angle (radians) et d'une norme."""
        return Vector2(math.cos(angle) * length, math.sin(angle) * length)

    @staticmethod
    def zero() -> Vector2:
        """Vecteur nul, pratique comme valeur par défaut."""
        return Vector2(0.0, 0.0)
