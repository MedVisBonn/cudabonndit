#!/bin/bash
# Builds bonndit_oracle (Cython) against the installed bonndit of the hemitracts env.
set -e
cd "$(dirname "$0")"
PY=${PY:-$HOME/.miniforge/envs/hemitracts/bin/python}
SITE=$($PY -c "import bonndit, os; print(os.path.dirname(os.path.dirname(bonndit.__file__)))")
MKL_INC=${MKL_INC:-/opt/intel/oneapi/mkl/latest/include}
$PY - <<PYEOF
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
ext = Extension("bonndit_oracle", ["bonndit_oracle.pyx"], include_dirs=[numpy.get_include(), "$MKL_INC", "$SITE"])
setup(name="bonndit_oracle", ext_modules=cythonize([ext], include_path=["$SITE"], language_level=3),
      script_args=["build_ext", "--inplace"])
PYEOF
