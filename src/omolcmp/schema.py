"""The per-conformer table every loader writes, so matching and comparison are dataset-agnostic.

Columns
-------
conf_id   int64          row id, unique within one table
group_id  str            molecule identity (SPICE: HDF5 group name; OMol25: its mapped SMILES)
subset    str            source subset label ("" if the source has none)
charge    int16          total charge of the calculation
Z         list<int8>     atomic numbers, in the source's atom order
coords    list<float32>  Cartesian coordinates, Å, flattened (n_atoms × 3); both sources store float32
energy    float64        total energy, kcal/mol. float64 because SPICE stores float64 hartree and float32 at
                         ~1e6 kcal/mol only resolves 0.06–2 kcal/mol; OMol25's float32 values widen losslessly.
"""

import pyarrow as pa

HARTREE_TO_KCAL_PER_MOL = 627.5094740630558  # CODATA 2018 (scipy.constants)
BOHR_TO_ANGSTROM = 0.529177210903

SCHEMA = pa.schema(
    [
        ("conf_id", pa.int64()),
        ("group_id", pa.string()),
        ("subset", pa.string()),
        ("charge", pa.int16()),
        ("Z", pa.list_(pa.int8())),
        ("coords", pa.list_(pa.float32())),
        ("energy", pa.float64()),
    ]
)
