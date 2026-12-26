"""Model provider gateway (Adapter + Factory).

Exposes only provider-agnostic contracts (``models.interfaces``) and the factory
(``models.factory``). Must never import from ``rag`` or ``api``.
"""
