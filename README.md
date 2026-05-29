***majerus***

Overview
========

A Python package for predicting the results of college basketball games.

For Python 3.9+

Installation
============

Clone the repository, cd to the top directory and type
```bash
cd majerus
python -m pip install .
```
to install.

Add in the extra ```-e``` for developer (editable) mode.

Gradient boosting (xgboost)
===========================
XGBoost is an optional model backend, installed via the ``xgb`` extra
(``uv sync --all-extras`` includes it). On macOS its native library needs the
OpenMP runtime, which is not bundled:
```bash
brew install libomp
```
Without it, ``import xgboost`` raises a ``libomp.dylib`` load error; the
logistic-regression and random-forest backends work regardless. (Linux wheels,
including CI, ship with a usable OpenMP runtime.)

A simple example
===================
Coming soon!
