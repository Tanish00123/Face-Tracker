"""
recognition/
============
Face recognition module: enrollment, embedding, identity matching,
consent tracking, and async pipeline integration.
"""
from recognition.embedder import FaceEmbedder
from recognition.identity_store import IdentityStore
from recognition.consent_store import ConsentStore
from recognition.recognizer import FaceRecognizer
from recognition.async_recognizer import AsyncRecognizer

__all__ = [
    "FaceEmbedder",
    "IdentityStore",
    "ConsentStore",
    "FaceRecognizer",
    "AsyncRecognizer",
]
