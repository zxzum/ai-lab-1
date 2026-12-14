"""Поиск населённого пункта для команды /city (геокодинг Open-Meteo, как у get_weather)."""

import aiohttp

from app.mcp_server.weather import find_places
from app.storage.notification_repository import City

MAX_CANDIDATES = 5


async def lookup_places(query: str) -> list[City]:
    """Подходящие места без повторов. Бросает WeatherUpstreamError, если сервис недоступен."""
    async with aiohttp.ClientSession() as session:
        found = await find_places(session, query)
    unique: dict[tuple, City] = {}
    for item in found:
        city = City(
            name=item["name"],
            country=item.get("country", ""),
            region=item.get("admin1"),
            lat=item["latitude"],
            lon=item["longitude"],
        )
        unique.setdefault((city.name, city.country, city.region), city)
    return list(unique.values())[:MAX_CANDIDATES]
