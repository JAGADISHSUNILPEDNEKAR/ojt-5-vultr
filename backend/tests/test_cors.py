from fastapi.testclient import TestClient


def test_cors_options_preflight_production_vercel_allowed(client: TestClient) -> None:
    headers = {
        "Origin": "https://ojt-5-test.vercel.app",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type, Accept",
    }
    response = client.options("/api/v1/cases", headers=headers)
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "https://ojt-5-test.vercel.app"
    assert "POST" in response.headers.get("access-control-allow-methods", "")


def test_cors_options_preflight_vercel_preview_allowed(client: TestClient) -> None:
    headers = {
        "Origin": "https://ojt-5-test-preview-branch.vercel.app",
        "Access-Control-Request-Method": "POST",
    }
    response = client.options("/api/v1/cases", headers=headers)
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "https://ojt-5-test-preview-branch.vercel.app"


def test_cors_options_preflight_localhost_allowed(client: TestClient) -> None:
    headers = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "GET",
    }
    response = client.options("/api/v1/health", headers=headers)
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_disallowed_origin_rejected(client: TestClient) -> None:
    headers = {
        "Origin": "https://malicious-site.com",
        "Access-Control-Request-Method": "POST",
    }
    response = client.options("/api/v1/cases", headers=headers)
    assert response.status_code == 400
