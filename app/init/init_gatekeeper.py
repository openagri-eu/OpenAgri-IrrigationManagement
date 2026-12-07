import requests
from requests import RequestException

from core.config import settings

from api.api_v1.endpoints import dataset, eto, location

def register_apis_to_gatekeeper():

    try:
        at = requests.post(
            url=str(settings.GATEKEEPER_BASE_URL) + "/api/login/",
            headers={"Content-Type": "application/json"},
            json={
                "username": "{}".format(settings.GATEKEEPER_USERNAME),
                "password": "{}".format(settings.GATEKEEPER_PASSWORD)
            }
        )
    except RequestException:
        return

    temp = at.json()

    access = temp["access"]
    refresh = temp["refresh"]


    # Registration: every route of these routers, under its prefix. The routes are read from the routers
    # themselves, because FastAPI 0.13x and later no longer copies routes into a router that includes them.

    routers_to_register = (
        ("/dataset", dataset.router),
        ("/eto", eto.router),
        ("/location", location.router),
    )
    apis_to_register = [
        (prefix + route.path, route.methods)
        for prefix, router in routers_to_register
        for route in router.routes
    ]

    for path, methods in apis_to_register:

        try:
            requests.post(
                url=str(settings.GATEKEEPER_BASE_URL) + "/api/register_service/",
                headers={"Content-Type": "application/json", "Authorization" : "Bearer {}".format(access)},
                json={
                    "base_url": "http://{}:{}/".format(settings.SERVICE_NAME, settings.SERVICE_PORT),
                    "service_name": settings.SERVICE_NAME,
                    "endpoint": "api/v1/" + path.strip("/"),
                    "methods": list(methods)
                }
            )
        except RequestException:
            try:
                requests.post(
                    url=str(settings.GATEKEEPER_BASE_URL) + "/api/logout/",
                    headers={"Content-Type": "application/json"},
                    json={"refresh": refresh}
                )
            except RequestException:
                return
            return

    try:
        requests.post(
            url=str(settings.GATEKEEPER_BASE_URL) + "/api/logout/",
            headers={"Content-Type": "application/json"},
            json={"refresh": refresh}
        )
    except RequestException:
        return

    return