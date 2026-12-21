import unittest

import numpy as np

from digimicpy.micrm import micrm_rhs, solve_micrm
from digimicpy.model import MiCRMParameters


class MiCRMDynamicsTests(unittest.TestCase):
    def test_rhs_matches_hand_calculated_fluxes(self):
        parameters = MiCRMParameters(
            uptake=[[2.0, 1.0]],
            mortality=[0.5],
            resource_supply=[1.0, 2.0],
            resource_decay=[0.1, 0.2],
            leakage=[[[0.1, 0.1], [0.05, 0.05]]],
            leakage_fraction=[0.2, 0.1],
        )

        derivative = micrm_rhs(0.0, [3.0, 4.0, 5.0], parameters)

        np.testing.assert_allclose(derivative, [31.2, -20.25, -10.85])

    def test_saturating_flux_drives_growth_removal_and_leakage(self):
        args = dict(uptake=[[2., 1.]], mortality=[0.], resource_supply=[0., 0.],
                    resource_decay=[0., 0.], leakage=[[[0., .25], [0., 0.]]],
                    leakage_fraction=[.25, 0.])
        for k in ([4., np.inf], [[4., np.inf]]):
            params = MiCRMParameters(**args, half_saturation=k)
            self.assertFalse(params.half_saturation.flags.writeable)
            self.assertNotEqual(params, MiCRMParameters(**args))
            # At R=K the first flux halves to 12, of which 3 leak into resource 2.
            np.testing.assert_allclose(micrm_rhs(0, [3., 4., 5.], params), [24., -12., -12.])
        for invalid in ([1.], [0., 1.], [-1., 1.], [np.nan, 1.]):
            with self.assertRaises(ValueError):
                MiCRMParameters(**args, half_saturation=invalid)

    def test_rhs_is_independent_of_time(self):
        parameters = MiCRMParameters(
            uptake=[[1.0]],
            mortality=[0.2],
            resource_supply=[0.5],
            resource_decay=[0.1],
            leakage=[[[0.0]]],
            leakage_fraction=[0.0],
        )
        state = [0.25, 0.75]

        np.testing.assert_allclose(
            micrm_rhs(0.0, state, parameters),
            micrm_rhs(10.0, state, parameters),
        )

    def test_rhs_rejects_invalid_state(self):
        parameters = MiCRMParameters(
            uptake=[[1.0]],
            mortality=[0.2],
            resource_supply=[0.5],
            resource_decay=[0.1],
            leakage=[[[0.0]]],
            leakage_fraction=[0.0],
        )

        for state in (
            [1.0],
            [[1.0, 1.0]],
            [1.0, np.nan],
            np.array([1.0 + 2.0j, 1.0]),
        ):
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    micrm_rhs(0.0, state, parameters)

    def test_solver_returns_expected_supply_decay_trajectory(self):
        parameters = MiCRMParameters(
            uptake=[[1.0]],
            mortality=[0.0],
            resource_supply=[1.0],
            resource_decay=[1.0],
            leakage=[[[0.0]]],
            leakage_fraction=[0.0],
        )
        initial_state = np.array([0.0, 0.0])

        result = solve_micrm(
            parameters,
            initial_state,
            (0.0, 1.0),
            t_eval=[0.0, 0.5, 1.0],
            rtol=1e-9,
            atol=1e-11,
        )

        self.assertTrue(result.success, result.message)
        self.assertEqual(result.y.shape, (2, 3))
        np.testing.assert_allclose(result.y[:, 0], initial_state)
        np.testing.assert_allclose(result.y[0], np.zeros(3), atol=1e-10)
        np.testing.assert_allclose(result.y[1, -1], 1.0 - np.exp(-1.0), rtol=1e-8)

    def test_solver_rejects_negative_initial_state(self):
        parameters = MiCRMParameters(
            uptake=[[1.0]],
            mortality=[0.0],
            resource_supply=[1.0],
            resource_decay=[1.0],
            leakage=[[[0.0]]],
            leakage_fraction=[0.0],
        )

        with self.assertRaisesRegex(ValueError, "nonnegative"):
            solve_micrm(parameters, [-0.1, 1.0], (0.0, 1.0))

    def test_solver_preserves_standard_event_callback_signature(self):
        parameters = MiCRMParameters(
            uptake=[[1.0]],
            mortality=[0.0],
            resource_supply=[1.0],
            resource_decay=[1.0],
            leakage=[[[0.0]]],
            leakage_fraction=[0.0],
        )

        def resource_reaches_half(time, state):
            del time
            return state[1] - 0.5

        resource_reaches_half.terminal = True
        result = solve_micrm(
            parameters,
            [0.0, 0.0],
            (0.0, 2.0),
            events=resource_reaches_half,
        )

        self.assertTrue(result.success, result.message)
        self.assertEqual(len(result.t_events[0]), 1)
        np.testing.assert_allclose(result.t_events[0][0], np.log(2.0), rtol=1e-4)

    def test_solver_preserves_standard_jacobian_callback_signature(self):
        parameters = MiCRMParameters(
            uptake=[[1.0]],
            mortality=[0.0],
            resource_supply=[1.0],
            resource_decay=[1.0],
            leakage=[[[0.0]]],
            leakage_fraction=[0.0],
        )

        def jacobian(time, state):
            del time
            consumer, resource = state
            return np.array([[resource, consumer], [-resource, -consumer - 1.0]])

        result = solve_micrm(
            parameters,
            [0.1, 0.0],
            (0.0, 0.1),
            method="BDF",
            jac=jacobian,
        )

        self.assertTrue(result.success, result.message)


if __name__ == "__main__":
    unittest.main()
