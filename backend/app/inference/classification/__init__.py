"""Tumour-type classification pipeline.

Kept deliberately free of eager submodule imports: the training pipeline under
``training/classification/`` imports ``config`` and ``preprocessing`` from this
package without wanting FastAPI, SQLAlchemy or a Settings object on its path.
Import the submodule you need.
"""
