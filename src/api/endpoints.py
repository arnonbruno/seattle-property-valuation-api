import logging
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from utils.loader import HOUSE_FEATURES, get_resources

logger = logging.getLogger(__name__)
router = APIRouter()


class HomeFeatures(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)

    bedrooms: Optional[float] = Field(default=None, ge=0)
    bathrooms: Optional[float] = Field(default=None, ge=0)
    sqft_living: Optional[float] = Field(default=None, gt=0)
    sqft_lot: Optional[float] = Field(default=None, gt=0)
    floors: Optional[float] = Field(default=None, gt=0)
    sqft_above: Optional[float] = Field(default=None, gt=0)
    sqft_basement: Optional[float] = Field(default=None, ge=0)
    zipcode: str = Field(..., min_length=5, max_length=10)


@router.get("/health")
async def health_check():
    """Return 200 if the API and model resources are ready to serve requests."""
    get_resources()
    return {"status": "healthy"}


@router.post("/predict")
def predict(home_features: HomeFeatures):
    resources = get_resources()

    demographic_info = resources.demographics.get(home_features.zipcode)
    if demographic_info is None:
        logger.warning("Prediction requested for unknown zipcode=%s", home_features.zipcode)
        raise HTTPException(
            status_code=422,
            detail=f"Zipcode '{home_features.zipcode}' not found in demographics data.",
        )

    feature_values = home_features.model_dump(exclude={"zipcode"})
    if any(feature_values[col] is None for col in HOUSE_FEATURES):
        raw_row = np.array(
            [
                np.nan if feature_values[col] is None else feature_values[col]
                for col in HOUSE_FEATURES
            ],
            dtype=np.float64,
        ).reshape(1, -1)
        imputed_row = resources.imputer.transform(raw_row)[0]
        for col, val in zip(HOUSE_FEATURES, imputed_row):
            feature_values[col] = float(val)

    combined = {**feature_values, **demographic_info}
    input_data = pd.DataFrame(
        [[combined[col] for col in resources.model_features]],
        columns=resources.model_features,
    )

    prediction = resources.model.predict(input_data)
    return {"predicted_price": float(prediction[0])}
