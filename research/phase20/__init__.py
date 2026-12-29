"""Private research request and result interface. No weight loading on import."""
from .interface import INDEPENDENT, JOINT, Request, checked_json, download, ranked

__all__ = ["INDEPENDENT", "JOINT", "Request", "checked_json", "download", "ranked"]
