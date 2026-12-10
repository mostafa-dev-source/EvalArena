
import time

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from evalarena.api.schemas.evaluation import (
    EvaluationRequest,
    EvaluationResponse,
)


class EvaluationService:
    """
    Business logic for classification evaluation.

    Independent of HTTP routing.
    """

    def evaluate(
        self,
        request: EvaluationRequest,
    ) -> EvaluationResponse:

        start = time.perf_counter()

        y_true = request.y_true
        y_pred = request.y_pred

        accuracy = accuracy_score(
            y_true,
            y_pred,
        )

        # Macro averaging gives each class equal
        # importance, regardless of class frequency.
        precision = precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return EvaluationResponse(
            model_name=request.model_name,
            accuracy=float(accuracy),
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1),
            total_samples=len(y_true),
            latency_ms=latency_ms,
        )
