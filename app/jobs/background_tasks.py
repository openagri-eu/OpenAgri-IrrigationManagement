"""The nightly job that calculates and stores today's ETo for every location from Open-Meteo's weather."""

import datetime
import logging

import pandas as pd
import requests
from eto import ETo
from requests import RequestException

import db.session
from core.config import settings
from crud import eto
from models import Location
from schemas import EToInputData, EtoCreate

logger = logging.getLogger(__name__)

# The daily weather the ETo calculation needs, yesterday's and today's ([1] is today).
FORECAST_DAILY_VARIABLES = (
    "temperature_2m_max,temperature_2m_mean,relative_humidity_2m_mean,pressure_msl_mean,surface_pressure_mean,"
    "wind_speed_10m_mean,temperature_2m_min"
)


def get_weather_data():
    """Stores today's ETo for every location; a location whose weather fails is logged and skipped."""
    session = db.session.SessionLocal()
    try:
        _store_todays_eto(session)
    finally:
        session.close()


def _store_todays_eto(session):
    locations = session.query(Location).all()

    if len(locations) == 0:
        return

    weather_info = []
    for location in locations:
        try:
            response = requests.get(
                url="{}?latitude={}&longitude={}&daily={}&timezone=auto&past_days=1&forecast_days=1".format(
                    settings.OPEN_METEO_FORECAST_URL, location.latitude, location.longitude,
                    FORECAST_DAILY_VARIABLES),
                timeout=120
            )
        except RequestException:
            logger.warning("Couldn't reach Open-Meteo for location %s; no ETo for it today.", location.id,
                           exc_info=True)
            continue

        if not 200 <= response.status_code < 300:
            logger.warning("Open-Meteo answered HTTP %s for location %s; no ETo for it today.",
                           response.status_code, location.id)
            continue

        body = response.json()

        # Attempt to extract information
        try:
            weather = EToInputData(
                t_min=body["daily"]["temperature_2m_min"][1],
                t_max=body["daily"]["temperature_2m_max"][1],
                t_mean=body["daily"]["temperature_2m_mean"][1],
                rh_mean=body["daily"]["relative_humidity_2m_mean"][1],
                u_z=body["daily"]["wind_speed_10m_mean"][1],
                p=body["daily"]["surface_pressure_mean"][1] / 10,
                sea_level=int(body["daily"]["pressure_msl_mean"][1])
            )
        except Exception:
            logger.warning("Open-Meteo's weather for location %s couldn't be read; no ETo for it today.",
                           location.id, exc_info=True)
            continue

        weather_info.append((weather, location.latitude, location.longitude, location.id, body["elevation"]))

    eto_calculations = []

    for wi in weather_info:
        df_dict = {
            "T_min": [wi[0].t_min],
            "T_max": [wi[0].t_max],
            "T_mean": [wi[0].t_mean],
            "RH_mean": [wi[0].rh_mean],
            "U_z": [wi[0].u_z],
            "P": [wi[0].p]
        }
        df = pd.DataFrame(data=df_dict, index=[datetime.datetime.now()])

        eto_obj = ETo(df=df, lat=wi[1], lon=wi[2], freq="D", z_msl=wi[4], z_u=10)

        eto_calculations.append((wi, eto_obj.eto_fao()))

    today = datetime.date.today()
    stored = eto.batch_create(
        db=session,
        obj_in=[EtoCreate(date=today, value=c[1].iloc[0], location_id=c[0][3]) for c in eto_calculations]
    )
    if stored is not None:
        logger.info("Stored today's ETo for %s of %s locations.", len(stored), len(locations))
