import unittest

from quetzal.engine.nested_logit import (
    nested_logit_from_paths,
)

import pandas as pd
import numpy as np

u1 = -1  # this gives us probabilities of 25/75%
u2 = -(np.log(3) - u1)  # -2.09861 worst utility than u1

# quentin: 2 mode  diff (75/25%). simon: 2 mode equal (50/50%). martin: 2 rank diff (75/25%).
simple_paths = pd.DataFrame(
    {
        'origin': ['z1', 'z1', 'z1', 'z1', 'z1', 'z1'],
        'destination': ['z2', 'z2', 'z2', 'z2', 'z2', 'z2'],
        'route_type': ['rail', 'bus', 'rail', 'bus', 'bus', 'bus'],
        'utility': [u1, u2, u1, u1, u1, u2],
        'segment': ['quentin', 'quentin', 'simon', 'simon', 'martin', 'martin'],
        'expected_probability': [0.75, 0.25, 0.5, 0.5, 0.75, 0.25],
    }
)


ref_probabilities = pd.DataFrame(
    {
        'origin': ['z1', 'z1', 'z1'],
        'destination': ['z2', 'z2', 'z2'],
        'segment': ['quentin', 'simon', 'martin'],
        'bus': [0.5, 0.5, 1],
        'rail': [0.5, 0.5, 0],
        'pt': [1, 1, 1],
        'root': [1, 1, 1],
    }
)

mode_nests = {'root': ['pt'], 'pt': ['bus', 'rail']}
phi: dict[str, float] = {'root': 1, 'pt': 1, 'bus': 1, 'rail': 1}
inf = 100


def _nested_logit_from_paths(paths=simple_paths, mode_nests=mode_nests, phi=phi, **kwargs):
    p, mu, mp = nested_logit_from_paths(
        paths=paths,
        mode_nests=mode_nests,
        phi=phi,
        nchunks=1,
        workers=1,
        return_od_tables=True,
        **kwargs,
    )
    return p, mu, mp


class TestLogicFunctional(unittest.TestCase):
    def test_logit(self):
        p, _, _ = _nested_logit_from_paths(n_paths_max=None, inf=np.inf, engine='pandas')
        np.testing.assert_array_almost_equal(p['expected_probability'], p['probability'], 6)
        p, _, _ = _nested_logit_from_paths(n_paths_max=None, inf=np.inf, engine='polars')
        np.testing.assert_array_almost_equal(p['expected_probability'], p['probability'], 6)
        p, _, _ = _nested_logit_from_paths(n_paths_max=2, inf=np.inf, engine='pandas')
        np.testing.assert_array_almost_equal(p['expected_probability'], p['probability'], 6)
        p, _, _ = _nested_logit_from_paths(n_paths_max=2, inf=100, engine='pandas')
        np.testing.assert_array_almost_equal(p['expected_probability'], p['probability'], 6)
        p, _, _ = _nested_logit_from_paths(n_paths_max=None, inf=100, engine='pandas')
        np.testing.assert_array_almost_equal(p['expected_probability'], p['probability'], 6)

    def test_logit_incremental_consistent_with_probabilities(self):
        # same result as direct when utility are probabilities are coherents. (50% if u1=u2)
        ref_paths, _, ref_probs = _nested_logit_from_paths(paths=simple_paths)
        p, _, _ = _nested_logit_from_paths(
            paths=simple_paths,
            incremental=True,
            ref_paths=ref_paths,
            ref_probabilities=ref_probs,
            clip=10,
            inf=100,
        )
        # incremental logit on same path (ref == project: no changes to project normal logit)
        np.testing.assert_array_almost_equal(simple_paths['expected_probability'], p['probability'], 6)

        new_paths = simple_paths.copy()
        new_paths['utility'] = [u2, u2, u2, u2, u2, u2]  # was [u1, u2, u1, u1, u1, u2]
        ref_paths, _, ref_probs = _nested_logit_from_paths(paths=new_paths)
        p, _, _ = _nested_logit_from_paths(
            paths=simple_paths,
            incremental=True,
            ref_paths=ref_paths,
            ref_probabilities=ref_probs,
            clip=10,
            inf=100,
        )
        np.testing.assert_array_almost_equal(simple_paths['expected_probability'], p['probability'], 6)

    def test_logit_incremental(self):
        # test1.
        # same utility on ref and project. but probability are 50%
        # probability are 0.5 0.5 for utility u1,u2, so the result should be 0.5/0.5
        p, _, _ = _nested_logit_from_paths(
            paths=simple_paths,
            incremental=True,
            ref_paths=simple_paths,
            ref_probabilities=ref_probabilities,
            clip=10,
            inf=100,
        )
        expected = [0.5, 0.5, 0.5, 0.5, 0.75, 0.25]
        np.testing.assert_array_almost_equal(expected, p['probability'], 6)
        # test 2
        # ref_utility is u2 everywhere . but probs are 0.75,0.5,0 and 1
        ref_paths = simple_paths.copy()
        ref_paths['utility'] = [u2, u2, u2, u2, u2, u2]  # was [u1, u2, u1, u1, u1, u2]
        new_probabilities = ref_probabilities.copy()
        new_probabilities['bus'] = [0.75, 1, 1]  # was [0.5, 0.5, 1]
        new_probabilities['rail'] = [0.25, 0, 0]  # was [0.5, 0.5, 1]
        p, _, _ = _nested_logit_from_paths(
            paths=simple_paths,
            incremental=True,
            ref_paths=ref_paths,
            ref_probabilities=new_probabilities,
            clip=10,
            inf=100,
        )
        expected = [0.5, 0.5, 0, 1, 0.75, 0.25]
        np.testing.assert_array_almost_equal(expected, p['probability'], 6)
