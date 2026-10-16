import pdesolvers

import pdebench


def test_module_imports():
    assert pdesolvers.version() == pdebench.__version__


def test_openmp_flag_is_bool():
    assert isinstance(pdesolvers.has_openmp(), bool)
