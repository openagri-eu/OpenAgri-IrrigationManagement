"""
WKT lists each point as longitude then latitude. Parcel centres must come out as latitude = y and
longitude = x, wherever they are used: the locations Irrigation stores, the elevation check and the
weather lookups for Farm Calendar parcels.
"""
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi import HTTPException

from schemas import NewLocationWKT
from utils.fcutils import fetch_parcel_lat_lon, wkt_centroid_lat_lon

# A small parcel near Athens, in Farm Calendar's (standard) order: longitude first.
ATHENS_PARCEL = ("POLYGON ((23.7280 38.3090, 23.7300 38.3090, 23.7300 38.3110, "
                 "23.7280 38.3110, 23.7280 38.3090))")
ATHENS_LAT, ATHENS_LON = 38.3100, 23.7290


def test_wkt_centre_is_latitude_y_and_longitude_x():
    lat, lon = wkt_centroid_lat_lon(ATHENS_PARCEL)

    assert lat == pytest.approx(ATHENS_LAT)
    assert lon == pytest.approx(ATHENS_LON)


@pytest.mark.parametrize("text", ["", "   ", None, "POLYGON EMPTY"])
def test_wkt_centre_of_nothing_is_an_error(text):
    with pytest.raises(ValueError):
        wkt_centroid_lat_lon(text)


def test_farm_calendar_parcel_without_a_location_uses_its_boundary():
    parcel = {"location": {"lat": None, "long": None}, "hasGeometry": {"asWKT": ATHENS_PARCEL}}

    lat, lon = fetch_parcel_lat_lon(parcel)

    assert lat == pytest.approx(ATHENS_LAT)
    assert lon == pytest.approx(ATHENS_LON)


def test_farm_calendar_parcel_location_point_comes_first():
    parcel = {"location": {"lat": "38.30924716", "long": "23.72833467"}, "hasGeometry": {"asWKT": ATHENS_PARCEL}}

    assert fetch_parcel_lat_lon(parcel) == (38.30924716, 23.72833467)


@pytest.mark.parametrize("parcel", [
    {},
    {"location": None, "hasGeometry": None},
    {"location": {"lat": None, "long": None}, "hasGeometry": {"asWKT": None}},
])
def test_farm_calendar_parcel_without_location_or_boundary_is_a_400(parcel):
    with pytest.raises(HTTPException) as raised:
        fetch_parcel_lat_lon(parcel)

    assert raised.value.status_code == 400


def test_farm_calendar_parcel_with_unreadable_boundary_is_a_400():
    with pytest.raises(HTTPException) as raised:
        fetch_parcel_lat_lon({"location": {}, "hasGeometry": {"asWKT": "POLYGON ((1 2, oops))"}})

    assert raised.value.status_code == 400


# --- POST /api/v1/location/parcel-wkt/ --------------------------------------------------------------

def elevation_reply(elevation=120.0):
    reply = MagicMock(status_code=200)
    reply.json.return_value = {"results": [{"elevation": elevation}], "status": "OK"}
    return reply


@pytest.fixture
def location_endpoint(monkeypatch):
    from api.api_v1.endpoints import location as endpoint

    monkeypatch.setattr(endpoint.requests, "get", MagicMock(return_value=elevation_reply()))
    monkeypatch.setattr(endpoint, "location", MagicMock())  # the location CRUD
    return endpoint


def test_parcel_location_is_stored_and_checked_latitude_first(location_endpoint):
    location_endpoint.add_location_wkt(NewLocationWKT(coordinates=ATHENS_PARCEL), db=MagicMock())

    url = location_endpoint.requests.get.call_args.kwargs["url"]
    queried_lat, queried_lon = map(float, parse_qs(urlparse(url).query)["locations"][0].split(","))
    assert queried_lat == pytest.approx(ATHENS_LAT)  # opentopodata takes "latitude,longitude"
    assert queried_lon == pytest.approx(ATHENS_LON)

    stored = location_endpoint.location.create.call_args.kwargs["obj_in"]
    assert stored.latitude == pytest.approx(ATHENS_LAT)
    assert stored.longitude == pytest.approx(ATHENS_LON)


def test_parcel_with_impossible_latitude_is_refused_without_a_lookup(location_endpoint):
    with pytest.raises(HTTPException) as raised:
        location_endpoint.add_location_wkt(
            NewLocationWKT(coordinates="POLYGON ((10 95, 11 95, 11 96, 10 96, 10 95))"), db=MagicMock())

    assert raised.value.status_code == 400
    assert "longitude first" in raised.value.detail
    location_endpoint.requests.get.assert_not_called()
    location_endpoint.location.create.assert_not_called()


def test_parcel_outside_europe_is_refused_with_a_hint_about_the_order(location_endpoint):
    location_endpoint.requests.get.return_value = elevation_reply(elevation=None)

    with pytest.raises(HTTPException) as raised:
        # The Athens parcel written latitude first lands in Saudi Arabia, outside the elevation data.
        location_endpoint.add_location_wkt(
            NewLocationWKT(coordinates="POLYGON ((38.309 23.728, 38.309 23.730, 38.311 23.730, 38.309 23.728))"),
            db=MagicMock())

    assert raised.value.status_code == 400
    assert "longitude first" in raised.value.detail
    location_endpoint.location.create.assert_not_called()
