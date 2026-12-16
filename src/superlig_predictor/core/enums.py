from enum import StrEnum


class MatchStatus(StrEnum):
    SCHEDULED = "scheduled"
    FINISHED = "finished"
    POSTPONED = "postponed"


class Competition(StrEnum):
    SUPER_LIG = "TR_SL"
    TURKISH_CUP = "TR_CUP"
    CHAMPIONS_LEAGUE = "UCL"
    EUROPA_LEAGUE = "UEL"
    CONFERENCE_LEAGUE = "UECL"


class SeasonScope(StrEnum):
    FULL = "full"                        # Tüm maç + oyuncu verisi
    FORMATIONS_ONLY = "formations_only"  # Sadece maç / dizilim / xG


class AvailabilityStatus(StrEnum):
    INJURED = "injured"
    SUSPENDED = "suspended"
    DOUBTFUL = "doubtful"
    EXCLUDED = "excluded"
    AVAILABLE = "available"
