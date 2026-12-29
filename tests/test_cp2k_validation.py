"""Regression tests for rigid defect/pristine pairing and CP2K output gating."""
import os
import tempfile
import unittest

from pymatgen.core import Lattice, Structure

from cp2k_input_writer import _validate_rigid_pair, parse_cp2k_output


class RigidPairTests(unittest.TestCase):
    def setUp(self):
        self.pristine = Structure(
            Lattice.cubic(4.0),
            ["Ti", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.5]],
        )

    def test_vacancy_requires_exactly_one_removed_atom(self):
        defect = Structure(
            self.pristine.lattice, ["Ti"], [[0, 0, 0]]
        )
        _validate_rigid_pair(
            self.pristine, defect,
            {"defect_type": "vacancy", "defect_species": "O"},
        )

    def test_substitution_requires_one_species_change_at_fixed_site(self):
        defect = Structure(
            self.pristine.lattice,
            ["Ti", "F"],
            [[0, 0, 0], [0.5, 0.5, 0.5]],
        )
        _validate_rigid_pair(
            self.pristine, defect,
            {
                "defect_type": "substitutional",
                "original_species": "O",
                "dopant_species": "F",
            },
        )

    def test_coordinate_change_is_rejected(self):
        defect = Structure(
            self.pristine.lattice, ["Ti"], [[0, 0, 0]]
        )
        defect.append("O", [0.51, 0.5, 0.5])
        with self.assertRaises(ValueError):
            _validate_rigid_pair(
                self.pristine, defect,
                {"defect_type": "vacancy", "defect_species": "O"},
            )


class CP2KOutputGateTests(unittest.TestCase):
    def _parse(self, text):
        handle, path = tempfile.mkstemp(suffix=".out")
        try:
            with os.fdopen(handle, "w") as stream:
                stream.write(text)
            return parse_cp2k_output(path)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_converged_normal_output_exposes_energy(self):
        result = self._parse(
            " SCF run converged in 12 steps\n"
            " ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]: -123.456\n"
            " PROGRAM ENDED AT 2026-01-01 00:00:00\n"
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["total_energy_Ha"], -123.456)

    def test_later_nonconverged_scf_invalidates_energy(self):
        result = self._parse(
            " SCF run converged in 12 steps\n"
            " SCF run NOT converged\n"
            " ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]: -123.456\n"
            " PROGRAM ENDED AT 2026-01-01 00:00:00\n"
        )
        self.assertFalse(result["success"])
        self.assertIsNone(result["total_energy_Ha"])

    def test_abnormal_termination_invalidates_energy(self):
        result = self._parse(
            " SCF run converged in 12 steps\n"
            " ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]: -123.456\n"
            " PROGRAM STOPPED IN force_eval\n"
        )
        self.assertFalse(result["success"])
        self.assertIsNone(result["total_energy_Ha"])


if __name__ == "__main__":
    unittest.main()
