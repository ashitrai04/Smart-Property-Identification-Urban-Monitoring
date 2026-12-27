"""Inland-water primary productivity and water quality (GSH-FISH-01).

Sentinel-2 retrieval of chlorophyll-a, turbidity and trophic state over
standing inland water, the two independent routes from those to a fish-yield
estimate, and the reliability matrix that records which parameters this
platform refuses to report at all.

`router` is the FastAPI surface; see api.py for the endpoint list.
"""
from .api import router

__all__ = ["router"]
