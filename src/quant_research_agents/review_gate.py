import json

from pydantic import ValidationError

from .models import Review
from .operations import structured
from .reporting import ReviewValidationError, validate_review


def checked_review(service, state):
    try:
        review = Review.model_validate(structured(state.get("review")))
    except (ValidationError, json.JSONDecodeError) as error:
        raise ReviewValidationError("review JSON must match the Review schema") from error
    experiment_id = state.get("experiment_id")
    result = service.store.get(experiment_id) if experiment_id else None
    if review.status == "refused":
        if experiment_id:
            raise ReviewValidationError("review refused after an experiment; review its results")
        if review.claims:
            raise ReviewValidationError("a refusal cannot contain numerical claims")
    else:
        if result is None:
            raise ReviewValidationError("no executed experiment to report; explain the refusal")
        validate_review(review, result, state.get("evidence", []), state.get("macro_context"))
    return review, result
