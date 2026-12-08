import os
os.environ["DATABASE_URL"]="sqlite://"
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
import app as service
from fastapi.testclient import TestClient
service.engine=create_engine("sqlite://",connect_args={"check_same_thread":False},poolclass=StaticPool)
service.Base.metadata.create_all(service.engine)
client=TestClient(service.app)
def test_health():
    assert client.get("/health").status_code==200
def test_invalid():
    assert client.post("/predict",json={"text":""}).status_code==422
def test_predict(monkeypatch):
    monkeypatch.setattr(service,"classifier",lambda:lambda *a,**k:[{"label":"POSITIVE","score":.9}])
    assert client.post("/predict",json={"text":"great"}).json()["label"]=="POSITIVE"
def test_history():
    assert isinstance(client.get("/predictions").json(),list)
