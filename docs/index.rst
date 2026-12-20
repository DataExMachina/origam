.. pyGAM documentation master file, created by
   sphinx-quickstart on Sat Aug 18 15:42:53 2018.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.


Welcome to origam's documentation!
==================================

.. image:: ../imgs/logo.svg
    :width: 450px
    :alt: origam logo
    :align: center

|Zenodo|

|

Getting Started
===============

origam is a fork of `pyGAM <https://github.com/dswah/pyGAM>`_ — Generalized
Additive Models in Python — carrying the upstream library forward with a
reworked solver, statistics, and API. The API will be immediately familiar to anyone with experience
of scikit-learn or scipy.

If you're new to pyGAM, take a :ref:`Tour of pyGAM </notebooks/tour_of_pygam.ipynb>`
for an introduction to the package.

|

Installation
============

origam is not published to PyPI; install from the repository: ::

  pip install git+https://github.com/DataExMachina/origam.git

The package installs and imports as ``pygam``.

For development (editable install with the developer dependencies): ::

  pip install -e ".[dev]"

|

Dependencies
============
pyGAM is tested on Python 3.10+ and depends on ``NumPy``, ``SciPy``, and ``progressbar2``.

In addition to the above dependencies, the ``pygam.datasets`` submodule relies on ``Pandas``.

See `pyproject.toml <https://github.com/dswah/pyGAM/blob/main/pyproject.toml>`_ for detailed version information).

|

Citing pyGAM
============

  Servén D., Brummitt C. (2018). pyGAM: Generalized Additive Models in Python. Zenodo. `DOI: 10.5281/zenodo.1208723 <http://doi.org/10.5281/zenodo.1208723>`_

|

Contact
=======
To report an issue with pyGAM please use the `issue tracker <https://github.com/dswah/pyGAM/issues>`_.

|

License
=======
`Apache Software License 2.0 <https://github.com/dswah/pyGAM/blob/main/LICENSE>`_

|

Quick Start
===========
.. toctree::
    :maxdepth: 2

    notebooks/quick_start.ipynb

|

Tour of pyGAM
=============
.. toctree::
    :maxdepth: 2

    notebooks/tour_of_pygam.ipynb

|

User API
========
.. toctree::
   :maxdepth: 2

   reference/index

|

Indices and tables
==================
:ref:`genindex`



.. |Zenodo| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.1208723.svg
   :target: https://doi.org/10.5281/zenodo.1208723
