
from fastapi import APIRouter

from evalarena.training.trainer import get_models


router = APIRouter(
    prefix="/api/v1",
    tags=["Models"],
)


@router.get("/models")
def list_models():

    models = get_models()

    return {
        "total": len(models),
        "models": [
            {
                "name": name,
                "class_name": type(model).__name__,
                "framework": "scikit-learn",
                "parameters": model.get_params(),
            }
            for name, model in models.items()
        ],
    }
