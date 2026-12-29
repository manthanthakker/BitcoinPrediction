"""Compatibility import; implementations now live in btc_forecast.models."""
from .models.xgboost import fit_xgboost

__all__ = ['fit_xgboost']
