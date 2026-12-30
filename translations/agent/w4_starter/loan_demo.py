from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from fastapi.testclient import TestClient

app = FastAPI()

class Loan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item: str
    count: int = Field(strict=True, ge=1, le=4)

@app.post("/loans")
def preview(loan: Loan):
    return {"requested": loan.count, "item": loan.item}

with TestClient(app) as client:
    for count in (2, "2", 5):
        response = client.post(
            "/loans",
            json={"item": "白板笔", "count": count}
        )
        print(response.status_code, response.json())
