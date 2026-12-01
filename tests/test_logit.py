import unittest

from quetzal.engine.nested_logit import (
    nest_utility,
    nest_probabilities,
    group_paths,
    rank_and_filter_paths,
    rank_and_mode_utilities,
    _preparation,
    symmetrize_utilities,
    propagate_mode_utility,
    mode_probability,
    rank_probability,
    merge_probabilities_to_path,
    incremental_nest_utility,
    incremental_nest_probability,
    get_delta_mode_utilities,
    propagate_mode_utility_incremental,
    mode_probability_incremental,
)

import pandas as pd
import numpy as np

# with many ranks
paths1 = pd.DataFrame(
    {
        'origin': ['z1', 'z1', 'z1', 'z1', 'z1'],
        'destination': ['z2', 'z2', 'z2', 'z2', 'z2'],
        'route_type': ['bus', 'rail', 'subway', 'bus', 'bus'],
        'utility': [-3, -2, -1, -4, -1],
        'segment': ['quentin'] * 5,
    }
)

paths2 = pd.DataFrame(
    {
        'origin': ['z1', 'z1', 'z1', 'z1'],
        'destination': ['z2', 'z2', 'z2', 'z2'],
        'route_type': ['bus', 'rail', 'subway', 'subway'],
        'utility': [-3, -2, -1, -1],
        'segment': ['simon'] * 4,
    }
)

ref_paths1 = pd.DataFrame(
    {
        'origin': ['z1', 'z1', 'z1', 'z1'],
        'destination': ['z2', 'z2', 'z2', 'z2'],
        'route_type': ['bus', 'bus', 'rail', 'subway'],
        'utility': [-4, -3, -2, -1],
        'segment': ['quentin'] * 4,
    }
)

ref_probabilities1 = pd.DataFrame(
    {
        'origin': ['z1'],
        'destination': ['z2'],
        'segment': ['quentin'],
        'bus': [0.5],
        'rail': [0.4],
        'subway': [1.1],
        'pt': [1],
        'car': [0],
        'root': [1],
    }
)
mode_nests = {
    'root': ['pt', 'car'],
    'pt': ['bus', 'rail', 'subway'],
    'car': ['car'],
}
phi: dict[str, float] = {'root': 1, 'pt': 1, 'car': 1, 'bus': 1, 'rail': 1, 'subway': 1}
inf = 100

od_cols = ['origin', 'destination']
index_cols = [*od_cols, 'segment']


class TestLogit(unittest.TestCase):
    def setUp(self):
        self.paths = paths1
        self.mode_nests = mode_nests
        self.phi = phi

    def test_nest_utility(self):
        utilities = np.array([[-1, -1, -1]])
        _phi = 1
        res = nest_utility(utilities, _phi)
        expected = _phi * np.log(3 * np.exp(-1 / _phi))
        self.assertEqual(res[0][0], expected)

    def test_nest_utility_phi(self):
        # phi increase utility
        utilities = np.array([[-1, -1, -1]])
        first = nest_utility(utilities, 0.5)[0][0]
        second = nest_utility(utilities, 1)[0][0]
        self.assertTrue(first < second)

    def test_nest_utility_inf_have_no_impact(self):
        _phi = 2
        utilities = np.array([[-1, -1, -1]])
        first = nest_utility(utilities, _phi)

        utilities = np.array([[-1, -1, -1, -np.inf, -np.inf]])
        second = nest_utility(utilities, _phi)

        self.assertEqual(first[0][0], second[0][0])

        utilities = np.array([[-1, -1, -1, -100, -100]])
        third = nest_utility(utilities, _phi)
        # with -100. also equal
        self.assertAlmostEqual(first[0][0], third[0][0], 10)

    def test_nest_probability(self):
        _phi = 1
        probs = nest_probabilities(np.array([[-1, -2]]), phi=_phi)
        exp_mat = [_phi * np.exp(-1 / _phi), _phi * np.exp(-2 / _phi)]
        expected = [exp / sum(exp_mat) for exp in exp_mat]
        np.testing.assert_array_equal(probs[0], expected)

    def test_nest_probability_75_25(self):
        u1 = -1
        u2 = -(np.log(3) - u1)  # -2.09861
        probs = nest_probabilities(np.array([[u1, u2]]), phi=1)
        np.testing.assert_array_almost_equal([[0.75, 0.25]], probs, 6)

    def test_nest_probability_equal_probs(self):
        utilities = np.array([[1, 1, 1, 1]])
        res = nest_probabilities(utilities, phi=1)
        # all equal chances
        np.testing.assert_array_equal(res, utilities / 4)

    def test_nest_probability_only_diff_matter(self):
        utilities = np.array([[1, 0]])
        utilities = np.array([[4, 3]])
        res = nest_probabilities(utilities, phi=1)
        res2 = nest_probabilities(utilities, phi=1)
        np.testing.assert_array_almost_equal(res, res2, 6)

    ##

    def test_rank_and_filter_paths(self):
        od_cols = ['origin', 'destination']
        index_cols = [*od_cols, 'segment']
        rank_paths = rank_and_filter_paths(self.paths, index_cols=index_cols, n_paths_max=None, engine='pandas')
        res = rank_paths.groupby([*index_cols, 'route_type'])['rank'].unique()
        res = res.reset_index().set_index('route_type')
        np.testing.assert_array_equal(res.loc['bus']['rank'], [1, 2, 3])
        np.testing.assert_array_equal(res.loc['rail']['rank'], [1])
        np.testing.assert_array_equal(res.loc['subway']['rank'], [1])

    def test_rank_and_filter_paths_n_path_max(self):
        od_cols = ['origin', 'destination']
        index_cols = [*od_cols, 'segment']
        rank_paths = rank_and_filter_paths(self.paths, index_cols=index_cols, n_paths_max=2, engine='pandas')
        res = rank_paths.groupby([*index_cols, 'route_type'])['rank'].unique()
        res = res.reset_index().set_index('route_type')
        np.testing.assert_array_equal(res.loc['bus']['rank'], [2, 1])
        np.testing.assert_array_equal(res.loc['rail']['rank'], [1])
        np.testing.assert_array_equal(res.loc['subway']['rank'], [1])

        bus_utilities = rank_paths[rank_paths['route_type'] == 'bus'].sort_index()['utility'].to_numpy()
        # best utilities are kept
        np.testing.assert_array_equal(bus_utilities, [-3, -1])  # we dropped -4

    def test_rank_and_filter_paths_engine(self):

        rank_paths_1 = rank_and_filter_paths(self.paths, index_cols=index_cols, n_paths_max=2, engine='pandas')
        rank_paths_2 = rank_and_filter_paths(self.paths, index_cols=index_cols, n_paths_max=2, engine='polars')
        pd.testing.assert_frame_equal(rank_paths_1, rank_paths_2)

        rank_paths_1 = rank_and_filter_paths(self.paths, index_cols=index_cols, n_paths_max=None, engine='pandas')
        rank_paths_2 = rank_and_filter_paths(self.paths, index_cols=index_cols, n_paths_max=None, engine='polars')
        pd.testing.assert_frame_equal(rank_paths_1, rank_paths_2)

    def test_group_paths(self):
        paths = pd.concat([paths1, paths2])
        paths, group_serie = group_paths(paths, index_cols=index_cols, engine='polars')
        # create 2 groups
        self.assertTrue(len(paths['_group'].unique()) == 2)
        self.assertTrue(len(group_serie) == 2)
        # index are index_cols
        self.assertTrue(group_serie.index.names == index_cols)

    def test_group_paths_engine(self):
        paths = pd.concat([paths1, paths2])
        paths_1, group_serie_1 = group_paths(paths, index_cols=index_cols, engine='pandas')
        paths_2, group_serie_2 = group_paths(paths, index_cols=index_cols, engine='polars')
        pd.testing.assert_frame_equal(paths_1, paths_2)
        pd.testing.assert_series_equal(group_serie_1, group_serie_2)

    def test_rank_and_mode_utilities(self):
        paths = pd.concat([paths1, paths2], ignore_index=True)
        engine = 'pandas'
        n_paths_max = 10  # as we test rank_utility. need a n_path_max to have non random ranks
        ascending_modes, phi, _ = _preparation(self.mode_nests, self.phi)
        # descending_modes = list(reversed(ascending_modes))

        paths = rank_and_filter_paths(paths, index_cols=index_cols, n_paths_max=n_paths_max, engine=engine)
        paths, _ = group_paths(paths, index_cols=index_cols, engine=engine)

        rank_utilities, mode_utilities = rank_and_mode_utilities(paths, ascending_modes, phi, inf=inf)
        np.testing.assert_array_equal(rank_utilities['bus'][0], [-1, -3, -4])
        np.testing.assert_array_equal(rank_utilities['bus'][1], [-3, -inf, -inf])
        # we have 2 group. mode_utility should be of shape (2,1)
        for mode in ascending_modes:
            self.assertEqual(mode_utilities[mode].shape, (2, 1))
        # we have mode nest utility per _group.
        np.testing.assert_array_almost_equal(mode_utilities['bus'], [[-0.83015398], [-3]], 6)
        np.testing.assert_array_equal(mode_utilities['rail'], [[-2], [-2]])
        np.testing.assert_array_almost_equal(mode_utilities['subway'], [[-1], [-0.30685282]], 6)
        for mode in ['pt', 'car', 'root']:  # all other mode are -inf
            np.testing.assert_array_equal(mode_utilities[mode], [[-inf], [-inf]])

    def test_symmetrize_utilities(self):
        sym_paths = pd.DataFrame(
            {
                'origin': ['z1', 'z2', 'z3', 'z5'],
                'destination': ['z2', 'z1', 'z4', 'z6'],
                'route_type': ['bus', 'bus', 'bus', 'rail'],
                'utility': [-1, -2, -1, -1],
                'segment': ['fruit'] * 4,
            }
        )
        ascending_modes, phi, _ = _preparation(self.mode_nests, self.phi)

        paths = rank_and_filter_paths(sym_paths, index_cols=index_cols, n_paths_max=None, engine='pandas')
        paths, group_serie = group_paths(paths, index_cols=index_cols, engine='pandas')
        _, mode_utilities = rank_and_mode_utilities(paths, ascending_modes, phi, inf=inf)

        # (z1,z2) -1 & (z2,z1) -2:  sym = -1.5
        # (z2,z1) -2 & (z1,z2) -1:  sym = -1.5
        # (z3,z4) -1 no return:  	sym:-inf
        # (z5,z6) both missing: 	sym: -inf
        expected = ([-1.5], [-1.5], [-inf], [-inf])
        mode_utilities = symmetrize_utilities(mode_utilities, group_serie, inf)
        np.testing.assert_array_almost_equal(mode_utilities['bus'], expected)

    def test_propagate_mode_utility(self):
        mode_nests = {
            'root': ['pt', 'car'],
            'pt': ['buses', 'rail', 'subway'],
            'buses': ['brt', 'bus'],
            'car': ['car'],
        }
        phi: dict[str, float] = {'root': 1, 'pt': 1, 'car': 1, 'bus': 1, 'rail': 1, 'subway': 1, 'brt': 1}
        ascending_modes, phi, neighbors = _preparation(mode_nests, phi)
        mode_utilities = {
            'bus': np.array([[-1]]),
            'brt': np.array([[-1]]),
            'rail': np.array([[-1]]),
            'subway': np.array([[-inf]]),
            'buses': np.array([[-inf]]),
            'pt': np.array([[-inf]]),
            'car': np.array([[-inf]]),
            'root': np.array([[-inf]]),
        }
        # utils of bus and brt
        expected_buses = phi['buses'] * np.log(np.exp(-1 / phi['bus']) + np.exp(-1 / phi['brt']))
        # utils of buses, rail, subway
        expected_pt = phi['pt'] * np.log(
            np.exp(expected_buses / phi['buses']) + np.exp(-1 / phi['rail']) + np.exp(-inf / phi['subway'])
        )
        # utils of pt and car
        expected_root = phi['root'] * np.log(np.exp(expected_pt / phi['pt']) + np.exp(-inf / phi['car']))

        expected = {
            'bus': np.array([[-1]]),
            'brt': np.array([[-1]]),
            'rail': np.array([[-1]]),
            'buses': np.array([[expected_buses]]),
            'subway': np.array([[-inf]]),
            'pt': np.array([[expected_pt]]),
            'car': np.array([[-inf]]),
            'root': np.array([[expected_root]]),
        }
        mode_utilities = propagate_mode_utility(mode_utilities, ascending_modes, neighbors, phi, False)
        for mode in ascending_modes:
            self.assertEqual(mode_utilities[mode][0][0], expected[mode][0][0])

    def test_mode_probability(self):
        mode_nests = {'root': ['pt', 'car'], 'pt': ['bus', 'rail', 'subway'], 'car': ['car']}
        phi: dict[str, float] = {'root': 1, 'pt': 1, 'car': 1, 'bus': 1, 'rail': 1, 'subway': 1}
        ascending_modes, phi, neighbors = _preparation(mode_nests, phi)
        descending_modes = list(reversed(ascending_modes))

        mode_utilities = {
            'bus': np.array([[-1]]),
            'brt': np.array([[-1]]),
            'rail': np.array([[-1]]),
            'subway': np.array([[-inf]]),
            'car': np.array([[-0.30685282]]),
            'pt': np.array([[-0.30685282]]),
            'root': np.array([[0.38629436]]),
        }
        expected_probs = {
            'root': np.array([[1.0]]),
            'pt': np.array([[0.5]]),
            'car': np.array([[0.5]]),
            'bus': np.array([[0.25]]),
            'rail': np.array([[0.25]]),
            'subway': np.array([[0]]),
        }

        probs = mode_probability(mode_utilities, descending_modes, neighbors, phi, False)
        for mode in ascending_modes:
            # 0 may be like 1e-44 if inf is not (np.inf.) so almost equals
            self.assertAlmostEqual(probs[mode][0][0], expected_probs[mode][0][0], 10)

    def test_merge_probabilities_to_path(self):
        paths = pd.concat([paths1, paths2])
        ascending_modes, phi, neighbors = _preparation(self.mode_nests, self.phi)
        descending_modes = list(reversed(ascending_modes))
        paths = rank_and_filter_paths(paths, index_cols=index_cols, n_paths_max=10, engine='pandas')
        paths, _ = group_paths(paths, index_cols=index_cols, engine='pandas')
        rank_utilities, mode_utilities = rank_and_mode_utilities(paths, ascending_modes, phi, inf=inf)
        mode_utilities = propagate_mode_utility(mode_utilities, ascending_modes, neighbors, phi, False)
        mode_probabilities = mode_probability(mode_utilities, descending_modes, neighbors, phi, False)
        rank_probabilities = rank_probability(rank_utilities, phi, None, False)
        # could also create synthetic mode_probabilities and rank_probabilities to test this.
        paths = merge_probabilities_to_path(paths, rank_probabilities, mode_probabilities)

        for _group in paths['_group'].unique():
            path_group = paths[(paths['_group'] == _group)]
            for mode in path_group['route_type'].unique():
                filtered = path_group[path_group['route_type'] == mode]
                for rank, prob in filtered[['rank', 'probability']].to_numpy():
                    _rank = int(rank - 1)
                    assignment_share = rank_probabilities[mode][_group][_rank]
                    modal_split_share = mode_probabilities[mode][_group][0]
                    expected_prob = assignment_share * modal_split_share
                    # print(mode, rank, prob, expected_prob)
                    self.assertAlmostEqual(expected_prob, prob)


class TestLogitIncremental(unittest.TestCase):
    def setUp(self):
        self.paths = paths1
        self.mode_nests = mode_nests
        self.phi = phi

    def test_incremental_nest_utility(self):
        utilities = np.array([[-3, -2, -1]])
        probs = np.array([[0.3, 0.3, 0.4]])
        res = incremental_nest_utility(utilities, probs)
        expected = np.log(np.sum([np.exp(u) * p for u, p in zip(utilities, probs)]))
        self.assertEqual(res[0][0], expected)

    def test_incremental_nest_utility_inf(self):
        utilities = np.array([[-3, -2, -inf]])
        probs = np.array([[0.3, 0.3, 0.4]])
        res = incremental_nest_utility(utilities, probs)
        expected = np.log(np.sum([np.exp(u) * p for u, p in zip(utilities, probs)]))
        self.assertEqual(res[0][0], expected)
        # same value with actual inf
        utilities = np.array([[-3, -2, -np.inf]])
        res2 = incremental_nest_utility(utilities, probs)
        self.assertAlmostEqual(res[0][0], res2[0][0], 6)

    def test_incremental_nest_probability(self):
        utilities = np.array([[-1, -1, -1]])
        probs = np.array([[0.3, 0.3, 0.4]])
        res = incremental_nest_probability(utilities, probs)
        expected = [0.3, 0.3, 0.4]
        np.testing.assert_array_equal(res[0], expected)

    def test_incremental_nest_probability_inf(self):
        utilities = np.array([[-1, -1, -inf]])
        probs = np.array([[0.6, 0.3, 0.1]])
        res = incremental_nest_probability(utilities, probs)
        expected = [2 / 3, 1 / 3, 0]
        np.testing.assert_almost_equal(res[0], expected, 6)

    def test_merge_on_ref_probability(self):
        paths = pd.concat([paths1, paths2])
        ref_probabilities = pd.concat([ref_probabilities1])

        ascending_modes, _, _ = _preparation(self.mode_nests, self.phi)
        paths = rank_and_filter_paths(paths, index_cols=index_cols, n_paths_max=10, engine='pandas')
        paths, group_serie = group_paths(paths, index_cols=index_cols, engine='pandas')

        ref_probs = ref_probabilities.merge(group_serie, on=index_cols, how='right')
        ref_probs[ascending_modes] = ref_probs[ascending_modes].fillna(0)  # 0 prob for missing ref_probs
        ref_probs = ref_probs.sort_values('_group')
        # we dont have group 2 in ref, but its added with prob of 0 with  right merge.
        self.assertTrue(len(ref_probs) == 2)

    def test_rank_and_mode_utilities_incremental(self):
        paths = pd.concat([paths1, paths2])
        ref_paths = pd.concat([ref_paths1])

        ascending_modes, phi, _ = _preparation(self.mode_nests, self.phi)
        paths = rank_and_filter_paths(paths, index_cols=index_cols, n_paths_max=None, engine='pandas')
        paths, group_serie = group_paths(paths, index_cols=index_cols, engine='pandas')

        _ref_paths = rank_and_filter_paths(ref_paths, index_cols=index_cols, n_paths_max=None)
        _ref_paths = _ref_paths.merge(group_serie, on=index_cols, how='left')  # add _group
        n_groups = paths['_group'].max() + 1
        _, ref_mode_utilities = rank_and_mode_utilities(_ref_paths, ascending_modes, phi, n_groups=n_groups, inf=np.inf)
        # only have 1 path in reference. but sill return a correctly shaped ref_mode_utility (with 2 groups)
        expected = np.array([[-2.0], [-np.inf]])
        np.testing.assert_array_equal(ref_mode_utilities['rail'], expected)

        # when inf is not np.inf. we can get an utility like -98.9. because we get the next utility of -100,-100, etc
        _, ref_mode_utilities = rank_and_mode_utilities(_ref_paths, ascending_modes, phi, n_groups=n_groups, inf=100)
        expected = np.array([[-2.0], [-99.3]])
        np.testing.assert_array_almost_equal(ref_mode_utilities['rail'], expected, 1)

    def test_get_delta_mode_utilities(self):
        mode_utilities = {
            'bus': np.array([[-1], [-1], [-inf], [-inf], [-np.inf]]),
        }
        ref_mode_utilities = {
            'bus': np.array([[-2], [-inf], [-1], [-inf], [-np.inf]]),
        }
        delta_utilities = get_delta_mode_utilities(mode_utilities, ref_mode_utilities)
        # increased utility, increase from inf, diminushed to inf. no changes. no change(np.inf too)
        expected = np.array([[1], [99], [-99], [0], [0]])
        np.testing.assert_array_equal(delta_utilities['bus'], expected)

    def test_propagate_mode_utility_incremental(self):
        mode_nests = {
            'root': ['pt', 'car'],
            'pt': ['buses', 'rail', 'subway'],
            'buses': ['brt', 'bus'],
        }
        ascending_modes, _, neighbors = _preparation(mode_nests, None)
        mode_utilities = {
            'bus': np.array([[-1]]),
            'brt': np.array([[-1]]),
            'rail': np.array([[-1]]),
            'subway': np.array([[-inf]]),
            'buses': np.array([[-1]]),
            'pt': np.array([[-inf]]),
            'car': np.array([[-inf]]),
            'root': np.array([[-inf]]),
        }
        ref_probs = pd.DataFrame(
            {
                'bus': [0.4],
                'brt': [0.6],
                'rail': [0.3],
                'subway': [0.1],
                'buses': [0.6],
                'pt': [1],
                'car': [0],
                'root': [1],
            }
        )
        probs = ref_probs.T[0].to_dict()  # to dict for easy access
        # expected values
        expected_buses = np.log(np.exp(-1) * probs['bus'] + np.exp(-1) * probs['brt'])
        expected_pt = np.log(
            np.exp(expected_buses) * probs['buses'] + np.exp(-1) * probs['rail'] + np.exp(-inf) * probs['subway']
        )
        expected_root = np.log(np.exp(expected_pt) * probs['pt'] + np.exp(-inf) * probs['car'])
        expected = {
            'bus': np.array([[-1]]),
            'brt': np.array([[-1]]),
            'rail': np.array([[-1]]),
            'buses': np.array([[expected_buses]]),
            'subway': np.array([[-inf]]),
            'pt': np.array([[expected_pt]]),
            'car': np.array([[-inf]]),
            'root': np.array([[expected_root]]),
        }

        mode_utilities = propagate_mode_utility_incremental(
            mode_utilities, ascending_modes, neighbors, ref_probs, False
        )

        for mode in ascending_modes:
            self.assertAlmostEqual(mode_utilities[mode][0][0], expected[mode][0][0], 8)

    def test_mode_probability_incremental(self):
        mode_nests = {
            'root': ['pt', 'car'],
            'pt': ['bus', 'rail', 'subway'],
        }
        ascending_modes, _, neighbors = _preparation(mode_nests, None)
        descending_modes = list(reversed(ascending_modes))

        mode_utilities = {
            'bus': np.array([[-1]]),
            'rail': np.array([[-1]]),
            'subway': np.array([[-inf]]),
            'car': np.array([[-0.30685282]]),
            'pt': np.array([[-0.30685282]]),
            'root': np.array([[0.38629436]]),
        }
        ref_probs = pd.DataFrame(
            {
                'bus': [0.2],
                'rail': [0.4],
                'subway': [0.4],
                'pt': [0.5],
                'car': [0.5],
                'root': [1],
            }
        )
        expected_probs = {
            'root': np.array([[1.0]]),
            'pt': np.array([[0.5]]),
            'car': np.array([[0.5]]),
            'subway': np.array([[0]]),
            'rail': np.array([[0.5 * 0.4 / (0.4 + 0.2 + 0)]]),  # 50% x its nested prob (0.4/0.6)
            'bus': np.array([[0.5 * 0.2 / (0.4 + 0.2 + 0)]]),  # 50% x its nested prob (0.2/0.6)
        }

        probs = mode_probability_incremental(mode_utilities, descending_modes, neighbors, ref_probs, False)
        for mode in descending_modes:
            # 0 may be like 1e-44 if inf is not (np.inf.) so almost equals
            self.assertAlmostEqual(probs[mode][0][0], expected_probs[mode][0][0], 8)
