import os
from functools import lru_cache
from datetime import datetime, timezone
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, String, Float, DateTime, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session

engine=create_engine(os.getenv("DATABASE_URL","sqlite:///predictions.db"))
class Base(DeclarativeBase):
    pass
class Prediction(Base):
    __tablename__="predictions"
    id: Mapped[int]=mapped_column(primary_key=True)
    label: Mapped[str]=mapped_column(String(32))
    confidence: Mapped[float]=mapped_column(Float)
    timestamp: Mapped[datetime]=mapped_column(DateTime(timezone=True))
Base.metadata.create_all(engine)
app=FastAPI(title="Sentiment Analysis API")
class Input(BaseModel):
    text: str=Field(min_length=1,max_length=10000)
@lru_cache
def classifier():
    from transformers import pipeline
    return pipeline("sentiment-analysis",model=os.getenv("MODEL_PATH","model"))
@app.get("/health")
def health():
    return {"status":"ok"}
@app.post("/predict")
def predict(body:Input):
    result=classifier()(body.text,truncation=True,max_length=256)[0]
    with Session(engine) as db:
        db.add(Prediction(label=result["label"],confidence=result["score"],timestamp=datetime.now(timezone.utc)))
        db.commit()
    return {"label":result["label"],"confidence":result["score"]}
@app.get("/predictions")
def history():
    with Session(engine) as db:
        return [{"label":r.label,"confidence":r.confidence,"timestamp":r.timestamp} for r in db.scalars(select(Prediction).order_by(Prediction.id.desc()).limit(100))]
