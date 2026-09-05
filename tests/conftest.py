"""Synthetic structure files, so the suite needs no external data."""

import pytest

# Four atoms with distinct B-factors and one partial occupancy, in a P 21 21 21
# cell (four symmetry operators).
PDB_P212121 = """\
CRYST1   20.000   30.000   40.000  90.00  90.00  90.00 P 21 21 21    4
ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 11.50           N
ATOM      2  CA  ALA A   1       2.000   3.000   4.000  0.80 22.25           C
ATOM      3  C   ALA A   1       3.000   4.000   5.000  1.00 33.75           C
ATOM      4  O   ALA A   1       4.000   5.000   6.000  1.00 44.00           O
END
"""

# Same atoms, P 1, so symmetry expansion is a no-op.
PDB_P1 = """\
CRYST1   20.000   30.000   40.000  90.00  90.00  90.00 P 1           1
ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 11.50           N
ATOM      2  CA  ALA A   1       2.000   3.000   4.000  0.80 22.25           C
ATOM      3  C   ALA A   1       3.000   4.000   5.000  1.00 33.75           C
ATOM      4  O   ALA A   1       4.000   5.000   6.000  1.00 44.00           O
END
"""

# Triclinic P 1, to exercise the non-orthogonal geometry.
PDB_TRICLINIC = """\
CRYST1   10.000   12.000   14.000  88.00  95.00 101.00 P 1           1
ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 15.00           N
ATOM      2  CA  ALA A   1       2.000   3.000   4.000  1.00 25.00           C
END
"""

# No CRYST1 at all.
PDB_NO_CELL = """\
ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 11.50           N
END
"""


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


@pytest.fixture
def pdb_p212121(tmp_path):
    return _write(tmp_path, "p212121.pdb", PDB_P212121)


@pytest.fixture
def pdb_p1(tmp_path):
    return _write(tmp_path, "p1.pdb", PDB_P1)


@pytest.fixture
def pdb_triclinic(tmp_path):
    return _write(tmp_path, "triclinic.pdb", PDB_TRICLINIC)


@pytest.fixture
def pdb_no_cell(tmp_path):
    return _write(tmp_path, "no_cell.pdb", PDB_NO_CELL)
