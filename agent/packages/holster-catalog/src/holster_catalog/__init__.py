"""Holster's catalog core: the TMDB client and the agent over it.

`__all__` is the public API and what the version covers. holster_catalog.testing
is outside it."""

from importlib.metadata import version

from holster_catalog.catalog_tool import (
    CatalogToolError,
    ComposedReply,
    Composer,
    LookUpArgs,
    OutcomeCause,
    RelaxedConstraint,
    ResultsPageRequest,
    SearchArgs,
    TitleCache,
    TitleRef,
    TitlesRequest,
    TitleVerdict,
    enrich_watchlist,
    google_composer,
    results_page,
)
from holster_catalog.graph import CatalogGraph, TurnContext, TurnState, build_turn
from holster_catalog.rows import (
    BrowseSide,
    RowCache,
    RowCards,
    RowCardsRequest,
    RowEntry,
    RowPage,
    RowPageRequest,
    browse_day,
    row_cards,
    row_list,
    row_page,
)
from holster_catalog.tmdb import RegionProvider, TMDBClient, TMDBUnavailable
from holster_catalog.turn import (
    Intent,
    Message,
    Opener,
    Outcome,
    Results,
    Turn,
    TurnEvent,
    stream_turn,
)

__all__ = [
    "BrowseSide",
    "CatalogGraph",
    "CatalogToolError",
    "ComposedReply",
    "Composer",
    "Intent",
    "LookUpArgs",
    "Message",
    "Opener",
    "Outcome",
    "OutcomeCause",
    "RegionProvider",
    "RelaxedConstraint",
    "Results",
    "ResultsPageRequest",
    "RowCache",
    "RowCards",
    "RowCardsRequest",
    "RowEntry",
    "RowPage",
    "RowPageRequest",
    "SearchArgs",
    "TMDBClient",
    "TMDBUnavailable",
    "TitleCache",
    "TitleRef",
    "TitleVerdict",
    "TitlesRequest",
    "Turn",
    "TurnContext",
    "TurnEvent",
    "TurnState",
    "__version__",
    "browse_day",
    "build_turn",
    "enrich_watchlist",
    "google_composer",
    "results_page",
    "row_cards",
    "row_list",
    "row_page",
    "stream_turn",
]

__version__ = version("holster-catalog")
