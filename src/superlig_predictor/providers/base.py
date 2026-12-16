"""Veri sağlayıcı arayüzü. SofaScore, FotMob ve seed sağlayıcıları bunu uygular."""

from abc import ABC, abstractmethod

from superlig_predictor.providers.schemas import (
    AvailabilityDTO,
    FormationDTO,
    MatchDTO,
    OddsDTO,
    PlayerDTO,
    PlayerStatDTO,
    SeasonDTO,
    TeamDTO,
)


class SportsDataProvider(ABC):
    source_name: str

    @abstractmethod
    def get_seasons(self) -> list[SeasonDTO]: ...

    @abstractmethod
    def get_teams(self) -> list[TeamDTO]: ...

    @abstractmethod
    def get_players(self) -> list[PlayerDTO]: ...

    @abstractmethod
    def get_matches(self) -> list[MatchDTO]: ...

    @abstractmethod
    def get_formations(self) -> list[FormationDTO]: ...

    @abstractmethod
    def get_player_stats(self) -> list[PlayerStatDTO]: ...

    @abstractmethod
    def get_availability(self) -> list[AvailabilityDTO]: ...

    @abstractmethod
    def get_market_odds(self) -> list[OddsDTO]: ...
