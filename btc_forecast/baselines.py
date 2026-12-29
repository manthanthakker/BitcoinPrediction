"""Compatibility import; implementations now live in btc_forecast.models."""
from .models.persistence import Persistence
from .models.moving_average import MovingAverage

__all__ = ['Persistence', 'MovingAverage']
