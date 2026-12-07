"""
Registration of the service's endpoints with GateKeeper at start-up.

GateKeeper is replaced by a fake that answers the sign-in and records every request, so nothing leaves the test.
The registration reads the routes of the dataset, eto and location routers; FastAPI 0.13x and later no longer
copies routes into a router that includes them, which broke start-up once, so this is checked here.
"""
from unittest import mock

from api.api_v1.endpoints import dataset, eto, location
from init.init_gatekeeper import register_apis_to_gatekeeper


class _Answer:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def _register():
    calls = []

    def fake_post(url, headers=None, json=None, **kwargs):
        calls.append((url, json))
        return _Answer({"access": "access-token", "refresh": "refresh-token"} if url.endswith("/api/login/") else {})

    with mock.patch("init.init_gatekeeper.requests.post", side_effect=fake_post):
        register_apis_to_gatekeeper()
    return calls


def test_every_route_of_the_three_routers_is_registered_under_its_prefix():
    calls = _register()
    registered = {
        (body["endpoint"], tuple(sorted(body["methods"])))
        for url, body in calls
        if url.endswith("/api/register_service/")
    }
    expected = {
        ("api/v1/" + (prefix + route.path).strip("/"), tuple(sorted(route.methods)))
        for prefix, router in (("/dataset", dataset.router), ("/eto", eto.router), ("/location", location.router))
        for route in router.routes
    }
    assert registered == expected
    assert ("api/v1/dataset/{dataset_id}", ("GET",)) in registered


def test_signs_in_first_and_signs_out_at_the_end():
    calls = _register()
    assert calls[0][0].endswith("/api/login/")
    assert calls[-1][0].endswith("/api/logout/")
    assert calls[-1][1] == {"refresh": "refresh-token"}
