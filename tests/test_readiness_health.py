from backend.app.api.routes import router


def test_render_health_check_path_is_registered():
    paths = {route.path for route in router.routes}

    assert "/api/v1/health" in paths
    assert "/health" in paths
