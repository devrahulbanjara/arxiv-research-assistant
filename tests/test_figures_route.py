from fastapi.testclient import TestClient
from src.main import app

# No `with` block, so the lifespan (which loads models and Qdrant) never runs.
client = TestClient(app)


def test_ingested_figure_is_served():
    response = client.get("/figures/1706.03762/fig_0.png")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"


def test_figure_route_does_not_escape_its_directory():
    assert client.get("/figures/../pyproject.toml").status_code == 404
