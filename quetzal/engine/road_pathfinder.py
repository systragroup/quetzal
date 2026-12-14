import numpy as np
import geopandas as gpd
import pandas as pd
import polars as pl
from quetzal.engine.pathfinder_utils import build_index, get_path
from quetzal.engine.msa_trackers.links_tracker import LinksTracker
from quetzal.engine.msa_utils import (
    get_derivative,
    assign_volume_parallel,
    jam_time,
    apply_segment_cost,
    find_phi,
    find_beta,
    get_bfw_auxiliary_flow,
    shortest_path,
    assign_volume_on_links_parallel,
    get_relgap,
    get_sparse_volumes,
    get_sparse_matrix,
)

# base vdf
free_flow = 'time'
default_bpr = f'time * (1 + {0.15} * (flow/capacity)**{4})'
NTLEG_PENALTY = 1e9
LIMIT = NTLEG_PENALTY * 2 - 1


def to_polars(df):
    if 'geometry' in df.columns:
        return pl.DataFrame(df.drop(columns=['geometry']))
    return pl.DataFrame(df)


def init_network(sm, method='aon', segments=['car'], time_col='time', access_time='time', log=False):
    """
    Initialize the road network for the pathfinder.
    return links and zone_to_road concat with the correct columns
    """
    road_links = sm.road_links.copy()
    zone_to_road = sm.zone_to_road.copy()
    aon = method == 'aon'

    if aon:
        # drop dup for aon instead of asserting as we dont really care
        road_links = road_links.drop_duplicates(subset=['a', 'b'])
        zone_to_road = zone_to_road.drop_duplicates(subset=['a', 'b'])

    assert not road_links.set_index(['a', 'b']).index.has_duplicates, (
        'there are duplicated road_links (same a,b for a road_links)'
    )
    assert not zone_to_road.set_index(['a', 'b']).index.has_duplicates, (
        'there are duplicated zone_to_road (same a,b for a zone_to_road)'
    )
    assert not road_links.index.has_duplicates, 'there are duplicated index in road_links'
    if zone_to_road.index.has_duplicates:
        print('there are duplicated index in zone_to_road: force reindex')
        zone_to_road = sm.zone_to_road.reset_index(drop=True)

    assert time_col in road_links.columns, f'time_column: {time_col} not found in road_links.'

    test_zone_to_road_network(road_links, zone_to_road)
    zone_to_road = _zone_to_road_preparation(zone_to_road, segments, time_col, access_time, aon, log)
    # create DataFrame with road_links and zone to road
    network = _concat_connectors_to_roads(road_links, zone_to_road, segments, time_col, aon, log)

    # assert_links_are_polars_compatible
    network = network.drop(columns=['geometry'], errors='ignore')
    to_polars(network)  # just to try

    return network


def init_volumes(sm, od_set=None):
    # apply od_set to self.volumes
    try:
        volumes = sm.volumes.copy()
        if od_set is not None:
            od = pd.DataFrame(od_set, columns=['origin', 'destination'])
            volumes = od.merge(volumes, on=['origin', 'destination'], how='left').fillna(0)
    except AttributeError:
        print('self.volumes does not exist. od generated with self.zones, od_set')
        if od_set is None:
            zones = sm.zones.index.values
            od_set = []
            for o in zones:
                for d in zones:
                    od_set.append((o, d))
        volumes = pd.DataFrame(od_set, columns=['origin', 'destination'])
        volumes['volume'] = 0

    assert len(volumes) > 0
    test_zone_to_road_volumes(volumes, sm.zone_to_road)

    return volumes


def test_zone_to_road_network(road_links, zone_to_road):
    """
    test that all nodes in zone_to_road are in the road_links
    """
    assert 'direction' in zone_to_road, 'need direction with {access | eggress} in zone_to_road'

    access_nodes = set(zone_to_road[zone_to_road['direction'] == 'access']['b'])
    eggress_nodes = set(zone_to_road[zone_to_road['direction'] == 'eggress']['a'])

    nodes_set = set(road_links['a']).union(set(road_links['b']))

    if not access_nodes.issubset(nodes_set):
        missing_nodes = access_nodes - nodes_set
        raise ValueError(
            'access: Some road_nodes in zone_to_road are missing in road_links',
            missing_nodes,
        )
    if not eggress_nodes.issubset(nodes_set):
        missing_nodes = eggress_nodes - nodes_set
        raise ValueError(
            'eggress: Some road_nodes in zone_to_road are missing in road_links',
            missing_nodes,
        )


def test_zone_to_road_volumes(volumes, zone_to_road):
    zone_to_road_set = set(zone_to_road['a']).union(set(zone_to_road['b']))
    volumes_set = set(volumes['origin']).union(set(volumes['destination']))
    # check if all zones in volumes_set are in zone_to_road_set
    if not volumes_set.issubset(zone_to_road_set):
        # print elements that are not in zone_to_road_set
        missing_zones = volumes_set - zone_to_road_set
        raise ValueError(
            'Some zones in volumes are not in zone_to_road. add to zones_to_road or drop in volumes.',
            missing_zones,
        )


def _zone_to_road_preparation(zone_to_road, segments, time_col='time', access_time='time', aon=False, log=False):
    # prepare zone_to_road_links to the same format as road_links
    zone_to_road = zone_to_road.copy()
    zone_to_road[time_col] = zone_to_road[access_time]
    if not aon:
        if 'vdf' not in zone_to_road.columns:
            print("vdf not found in zone_to_road columns. Values set to 'free_flow'") if log else None
            zone_to_road['vdf'] = 'free_flow'
        if 'segments' not in zone_to_road.columns:
            print("segments not found in zone_to_road columns. set all segments allow'") if log else None
            zone_to_road['segments'] = [set(segments) for _ in range(len(zone_to_road))]

    return zone_to_road


def _concat_connectors_to_roads(road_links, zone_to_road, segments, time_col='time', aon=False, log=False):
    road_links['ntleg_penalty'] = 0
    zone_to_road['ntleg_penalty'] = np.where(zone_to_road['direction'] == 'access', NTLEG_PENALTY, 0)  # only on access
    if aon:
        columns = ['a', 'b', 'ntleg_penalty', time_col]
        links = pd.concat([road_links[columns], zone_to_road[columns]])
        # links.index = links.index.astype(str)
        return links
    else:
        if 'vdf' not in road_links.columns:
            print("vdf not found in road_links columns. Values set to 'default_bpr'") if log else None
            road_links['vdf'] = 'default_bpr'
        if 'segments' not in road_links.columns:
            print("segments not found in road_links columns. set all segments allowed on each links'") if log else None
            road_links['segments'] = [set(segments) for _ in range(len(road_links))]

        links = pd.concat([road_links, zone_to_road])
        # links.index = links.index.astype(str)

        links['flow'] = 0
        links['auxiliary_flow'] = 0
        for seg in segments:
            links[(seg, 'flow')] = 0
            links[(seg, 'auxiliary_flow')] = 0

        if 'base_flow' not in links.columns:
            links['base_flow'] = 0
        links['base_flow'] = links['base_flow'].fillna(0)

        links['jam_time'] = links[time_col]  # temporary. to test the cost function
        # vdf keys to string. polars doesnt like mixed key (int and str)
        # later we will convert vdf to str keys. vdf = {str(key): val for key, val in vdf.items()}
        links['vdf'] = links['vdf'].apply(str)
    return links


def assert_vdf_on_links(links, vdf):
    keys = set(links['vdf'])
    missing_vdf = keys - set(vdf.keys())
    assert len(missing_vdf) == 0, 'you should provide methods for the following vdf keys' + str(missing_vdf)


def assert_segs_in_cost_functions(segments, cost_functions):
    keys = set(segments)
    miss = keys - set(cost_functions.keys())
    assert len(miss) == 0, 'you should provide Cost function for the following segments' + str(miss)


def test_cost_functions(links: pd.DataFrame, cost_functions: dict):
    for seg, expr in cost_functions.items():
        test = np.isfinite(apply_segment_cost(links, expr))
        if not all(test):
            loc = np.where(~test)[0]
            print(f'evaluating the cost function yield NaN on some links. {seg} : {expr}')
            print('make sure the zone_to_road also contains every fields in the cost_function')
            print(links.iloc[loc].index)


def get_car_los(volumes, links, index, zones, weight_cols, num_cores=1):
    """get the car los paths for the given volumes and links"""
    reversed_index = {v: k for k, v in index.items()}
    car_los = volumes[['origin', 'destination', 'origin_index', 'destination_sparse']]
    _, predecessors = shortest_path(links, weight_cols, index, zones, num_cores=num_cores)
    odlist = list(zip(car_los['origin_index'].values, car_los['destination_sparse'].values))

    path_dict = {}
    for origin, destination in odlist:
        path = get_path(predecessors, origin, destination)
        path = [*map(reversed_index.get, path)]
        path_dict[(origin, destination)] = path

    car_los['path'] = car_los.set_index(['origin_index', 'destination_sparse']).index.map(path_dict)
    car_los = car_los.drop(columns=['origin_index', 'destination_sparse'])

    return car_los


def add_zone_to_zone_node(path, zone_to_zone_dict):
    o = path[0]
    d = path[-1]
    node = zone_to_zone_dict[(o, d)]
    return [o, node, d]


def get_car_los_time(car_los, time_dict: dict[tuple, float]):
    """
    Calculate the time for each path in car_los with on the road_links and zone_to_road.
    params:
        car_los:
        time_dict: links.set_index(['a', 'b'])['jam_time].to_dict()) with connectors
    return:
         car_los with [time, gtime, edge_path] columns
    """
    car_los['edge_path'] = car_los['path'].apply(lambda ls: list(zip(ls, ls[1:])))
    car_los['time'] = car_los['edge_path'].apply(lambda ls: sum([*map(time_dict.get, ls)]))
    car_los.loc[car_los['origin'] == car_los['destination'], 'time'] = 0.0
    car_los['gtime'] = car_los['time']
    return car_los


def links_to_expanded_links(links_with_zone_to_road: gpd.GeoDataFrame, u_turns=False):
    df = links_with_zone_to_road.reset_index()
    df1 = df.rename(columns={'index': 'from_link', 'a': 'a1', 'b': 'b1'})
    df2 = df[['index', 'a', 'b']].rename(columns={'index': 'to_link', 'a': 'a2', 'b': 'b2'})

    expanded_links = pd.merge(df1, df2, left_on='b1', right_on='a2')
    if not u_turns:  # remove U turn
        expanded_links = expanded_links[expanded_links['a1'] != expanded_links['b2']].reset_index(drop=True)

    # rename, reorder, clean
    expanded_links = expanded_links.rename(columns={'a1': 'from_node', 'b2': 'to_node', 'a2': 'mid_node'}).drop(
        columns=['b1']
    )
    expanded_links.index.name = 'index'
    expanded_links.index = 'ex_link_' + expanded_links.index.astype(str)

    def _reorder_columns(df, first=['from_link', 'to_link', 'from_node', 'mid_node', 'to_node']):
        all_cols = df.columns.tolist()
        remaining_cols = [col for col in all_cols if col not in first]
        return df[first + remaining_cols]

    expanded_links = _reorder_columns(expanded_links)
    return expanded_links


def fix_zone_to_road(
    ex_links: pd.DataFrame, links: gpd.GeoDataFrame, keep_connectors=False, keep_zone_to_zone=True
) -> pd.DataFrame:
    """
    remove links that go through zones and zone-to-zone links.
    if keep_connectors=False:
        change zone_to_road expanded links to only the zone index.
    else:
        add virtual connectors to zone_to_road.

    keep_zone_to_zone: keep links skipping road network. if 2 zones are connected with the same node for example
    """
    access = links[links['direction'] == 'access']
    egress = links[links['direction'] == 'eggress']
    zones_set = set(access['a']).union(set(egress['b']))
    # remove links that go through zones.
    ex_links = ex_links[~ex_links['mid_node'].isin(zones_set)]
    # remove zone to zone links.
    if not keep_zone_to_zone:
        ex_links = ex_links[~(ex_links['from_node'].isin(zones_set) & ex_links['to_node'].isin(zones_set))]
    # we need to add a virtual zone to keep the connectors, else, we dont wont know which zone to road is used
    if keep_connectors:
        # add virtual links to connect zones to its zone_to_road
        access = access.reset_index().rename(columns={'index': 'to_link', 'a': 'from_link', 'b': 'to_node'})
        access['mid_node'] = access['from_link']
        access['from_node'] = 'virtual'

        egress = egress.reset_index().rename(columns={'index': 'from_link', 'b': 'to_link', 'a': 'from_node'})
        egress['mid_node'] = egress['to_link']
        egress['to_node'] = 'virtual'
        egress['ntleg_penalty'] = 0  # dont want a penalty on egress

        connectors = pd.concat([access, egress])
        connectors.reset_index(drop=True)
        connectors.index = 'ztr_' + connectors.index.astype(str)

        # only apply ntleg_penalty to new virtual connectors.
        ex_links['ntleg_penalty'] = 0

        ex_links = pd.concat([ex_links, connectors])
    else:
        # rename zone-to-link
        cond = ex_links['from_node'].isin(zones_set)
        ex_links.loc[cond, 'from_link'] = ex_links.loc[cond, 'from_node']
        # rename link-to-zone
        cond = ex_links['to_node'].isin(zones_set)
        ex_links.loc[cond, 'to_link'] = ex_links.loc[cond, 'to_node']

    return ex_links


def expanded_path_to_nodes(
    path: list[str], links_to_nodes_dict: dict[str, tuple[str, str]], add_zones=True
) -> list[str]:
    """
    Convert a path of links to a path of nodes, removing duplicate nodes from overlaps.
    First and last elements are zones. The rest are link IDs.
    Example: ['zone1', 'link1', 'link2', 'zone2'] => ['zone1', 'node1', 'node2', 'node3', 'zone2']
    """
    if len(path) <= 2:
        return path  # just zone-to-zone, no links
    nodes_path = _expanded_path_to_nodes(path, links_to_nodes_dict)
    if add_zones:
        # we dont have zone_to_roads in the paths.need to add the zones back
        return [path[0], *nodes_path, path[-1]]  # origin and destination (zones)
    else:
        return nodes_path


def _expanded_path_to_nodes(path: list[str], links_to_nodes_dict: dict[str, tuple[str, str]]) -> list[str]:
    """
    Convert a path of links to a path of nodes, removing duplicate nodes from overlaps.
    First and last elements are zones. The rest are link IDs.
    Example: ['zone1', 'link1', 'link2', 'zone2'] => ['zone1', 'node1', 'node2', 'node3', 'zone2']
    """
    if len(path) <= 2:
        return path  # just zone-to-zone, no links
    nodes = [links_to_nodes_dict.get(path[1])[0]]  # first node a
    for link_id in path[1:-1]:
        node_b = links_to_nodes_dict.get(link_id)[1]
        nodes.append(node_b)  # only append the new one
    return nodes


def aon_roadpathfinder(links, volumes, time_col='time', num_cores=1):
    index = build_index(links[['a', 'b']].values)
    links['sparse_a'] = links['a'].apply(lambda x: index.get(x))
    links['sparse_b'] = links['b'].apply(lambda x: index.get(x))
    links = links.set_index(['sparse_a', 'sparse_b'])
    # reindex volumes
    volumes['origin_sparse'] = volumes['origin'].map(index.get)
    volumes['destination_sparse'] = volumes['destination'].map(index.get)
    # sparsify volumes keys
    volumes, origins = get_sparse_volumes(volumes, index)
    weight_cols = [time_col, 'ntleg_penalty']
    return get_car_los(volumes, links, index, origins, weight_cols, num_cores)


def msa_roadpathfinder(
    links,
    volumes,
    segments=['volume'],
    vdf={'default_bpr': default_bpr, 'free_flow': free_flow},
    method='bfw',
    maxiters=10,
    tolerance=0.01,
    log=False,
    time_col='time',
    tracker_plugin: LinksTracker = LinksTracker(),
    cost_functions: dict[str, str] | None = None,
    return_car_los=True,
    num_cores=1,
):
    """
    links: road_network with zone_to_road
    volumes: volumes to assign
    segments: list of segments (in volumes) to assign
    vdf = dict of function for the jam time.
    method = bfw, fw, msa
    maxiters = 10 : number of iteration.
    tolerance = 0.01 : stop condition for RelGap. (in percent)
    log = False : log data on each iteration.
    time_col='freeflow time column'. replace 'time' in vdf
    tracker_plugin=LinksTracker() track OD using a selected links
    cost_functions : if None return dict {seg:'jam_time'} for each segments.
    return_car_los: return the car los.,
    num_cores = 1 : for parallelization.
    """
    # preparation
    # vdf kets must be string for polars.
    vdf = {str(key): val for key, val in vdf.items()}
    assert_vdf_on_links(links, vdf)

    # if no cost function provided. just use jam_time for each segments
    if cost_functions is None:
        cost_functions = {seg: 'jam_time' for seg in segments}

    assert_segs_in_cost_functions(segments, cost_functions)
    test_cost_functions(links, cost_functions)
    # reindex links to sparse indexes (a,b)
    index = build_index(links[['a', 'b']].values)  # a:sparse
    links['sparse_a'] = links['a'].apply(lambda x: index.get(x))
    links['sparse_b'] = links['b'].apply(lambda x: index.get(x))
    links = links.reset_index().set_index(['sparse_a', 'sparse_b'])

    # reindex volumes
    volumes['origin_sparse'] = volumes['origin'].map(index.get)
    volumes['destination_sparse'] = volumes['destination'].map(index.get)

    # make lut where the keys are node_a * n_nodes + node_b. this encode tuple to a 1d array.
    keys = links.index
    n_nodes = max(max(key[0] for key in keys), max(key[1] for key in keys)) + 1
    n_links = len(links)
    lut = np.empty(n_nodes * (n_nodes + 1), dtype=np.int32)
    for i, (a, b) in enumerate(keys):
        key = np.int64(a) * n_nodes + b
        lut[key] = i
    # initialization
    plinks = to_polars(links)
    links['jam_time'] = jam_time(plinks, vdf, 'flow', time_col=time_col)
    plinks = plinks.with_columns(pl.Series('jam_time', links['jam_time']))
    for seg in segments:
        links[(seg, 'cost')] = apply_segment_cost(plinks, cost_functions[seg])

    # init track links

    if tracker_plugin():
        _tmp_dict = links['index'].to_dict()
        links_to_sparse = {v: k for k, v in _tmp_dict.items()}
        tracker_plugin.init(links_sparse_index=links.index, links_to_sparse=links_to_sparse, volumes=volumes)

    # doesnt change between iteration. faster to precompute
    segment_origins = {}
    segment_odv = {}
    segment_links_index = {}
    segment_targets = {}
    for seg in segments:
        segment_volumes, origins = get_sparse_volumes(volumes[volumes[seg] > 0], index)
        odv = segment_volumes[['origin_index', 'destination_sparse', seg]].values
        segment_origins[seg] = origins
        segment_odv[seg] = odv
        segment_links_index[seg] = links[links['segments'].apply(lambda x: seg in x)].index
        segment_volumes['_val'] = 0
        targets_mat = get_sparse_matrix(segment_volumes[['origin_index', 'destination_sparse', '_val']].values, index)
        segment_targets[seg] = targets_mat.astype(bool)

    relgap = np.inf
    relgap_list = []
    phi = 1  # first iteration is AON
    beta = [1.0, 0, 0]  # bfw coefficients
    print('it  |  Phi    |  Rel Gap (%)') if log else None
    # note: first iteration i == 0 is AON to initialized.
    for i in range(maxiters + 1):
        #
        # Routing and assignment
        #

        for seg in segments:
            origins = segment_origins[seg]
            odv = segment_odv[seg]
            segment_links = links.loc[segment_links_index[seg]]
            weight_cols = [(seg, 'cost'), 'ntleg_penalty']
            targets = segment_targets[seg]
            _, pred = shortest_path(segment_links, weight_cols, index, origins, targets, LIMIT, num_cores)

            links[(seg, 'auxiliary_flow')] = assign_volume_parallel(odv, pred, lut, n_nodes, n_links, num_cores)

            if tracker_plugin():
                tracker_plugin.assign(odv=odv, pred=pred, seg=seg, origins=origins, it=i)

        auxiliary_flow_cols = [(seg, 'auxiliary_flow') for seg in segments] + ['base_flow']
        links['auxiliary_flow'] = links[auxiliary_flow_cols].sum(axis=1)

        #
        # Get relGap with AON flow
        #
        if i > 0:  # Skip first iteration (AON and relgap = -inf)
            relgap = get_relgap(links, segments)
            relgap_list.append(relgap)
            print(f'{i:2}  |  {phi:.3f}  |  {relgap:.8f} ') if log else None

        #
        # find Phi, and BFW auxiliary flow modification
        #
        plinks = to_polars(links)
        if i == 0:
            pass
        elif method == 'bfw':  # if biconjugate: takes the 2 last direction
            if i > 2:
                derivative = get_derivative(plinks, vdf, cost_functions, segments, time_col=time_col)
                beta = find_beta(links, phi, segments, derivative)  # this is the previous phi (phi_-1)
            links = get_bfw_auxiliary_flow(links, beta, segments)
            links['auxiliary_flow'] = links[auxiliary_flow_cols].sum(axis=1)
            plinks = plinks.with_columns(pl.Series('auxiliary_flow', links['auxiliary_flow']))
            max_phi = 1 / i**0.5  # limit search space
            phi = find_phi(plinks, segments, vdf, cost_functions, bounds=(0, max_phi), time_col=time_col)
        elif method == 'fw':
            max_phi = 1 / i**0.5  # limit search space
            phi = find_phi(plinks, segments, vdf, cost_functions, bounds=(0, max_phi), time_col=time_col)
        else:  # msa
            phi = 1 / (i + 2)

        if tracker_plugin():
            tracker_plugin.add_weights(phi, beta, i)
        #
        # Update flow and jam_time (frank-wolfe)
        #
        for seg in segments:  # track per segments
            links[(seg, 'flow')] = (1 - phi) * links[(seg, 'flow')] + (phi * links[(seg, 'auxiliary_flow')])
        flow_cols = [(seg, 'flow') for seg in segments] + ['base_flow']
        links['flow'] = links[flow_cols].sum(axis=1)

        #
        # Update Time on links
        #
        plinks = to_polars(links)
        links['jam_time'] = jam_time(plinks, vdf, 'flow', time_col=time_col)
        plinks = plinks.with_columns(pl.Series('jam_time', links['jam_time']))
        for seg in segments:
            links[(seg, 'cost')] = apply_segment_cost(plinks, cost_functions[seg])

        # skip first iteration (AON asignment) as relgap in -inf
        if relgap <= tolerance:
            print('tolerance reached') if log else None
            break
    #
    # Finish: reindex back and get car_los
    #

    # drop columns
    to_drop = ['x1', 'x2', 'result', 'new_flow', 'auxiliary_flow']
    to_drop += [(seg, 's_k-1') for seg in segments]
    to_drop += [(seg, 's_k-2') for seg in segments]
    to_drop += [(seg, 'auxiliary_flow') for seg in segments]
    links = links.drop(columns=to_drop, errors='ignore')

    car_los = pd.DataFrame()

    if return_car_los:
        for seg in segments:
            # filter links to allowed segment
            segment_volumes, origins = get_sparse_volumes(volumes[volumes[seg] > 0], index)
            segment_links = links.loc[segment_links_index[seg]]
            weight_cols = [(seg, 'cost'), 'ntleg_penalty']
            temp_los = get_car_los(segment_volumes, segment_links, index, origins, weight_cols, num_cores)
            temp_los['segment'] = seg
            car_los = pd.concat([car_los, temp_los], ignore_index=True)

    links = links.set_index(['a', 'b'])  # go back to original indexes

    return links, car_los, relgap_list


def expanded_roadpathfinder(
    links: pd.DataFrame,
    volumes: pd.DataFrame,
    segments: list[str] = ['volume'],
    vdf: dict[str, str] = {'default_bpr': default_bpr, 'free_flow': free_flow},
    method='bfw',
    maxiters=10,
    tolerance=0.01,
    log=False,
    time_col='time',
    tracker_plugin: LinksTracker = LinksTracker(),
    turn_penalties: dict[str, str] = {},
    cost_functions: dict[str, str] | None = None,
    return_car_los=True,
    keep_connectors=False,
    num_cores=1,
):
    """
    links: road_network with zone_to_road
    volumes: volumes to assign
    segments: list of segments (in volumes) to assign
    vdf = dict of function for the jam time.
    method = bfw, fw, msa, aon
    maxiters = 10 : number of iteration.
    tolerance = 0.01 : stop condition for RelGap. (in percent)
    log = False : log data on each iteration.
    time_col='freeflow time column'. replace 'time' in vdf
    zone_penalty = 10e9 : penalty for zone to road links.
    track_links_list=[] list of link index to track flow at each iteration
    turn_penalties: dict of turn penalties {from_link: [to_link]}
    cost_functions : if None return dict {seg:'jam_time'} for each segments.
    return_car_los: return car los
    keep_connectors: will affect volumes on connectors too
    num_cores = 1 : for parallelization.
    """
    # vdf keys  must be string for polars
    vdf = {str(key): val for key, val in vdf.items()}
    assert_vdf_on_links(links, vdf)

    # if no cost function provided. just use jam_time for each segments
    if cost_functions is None:
        cost_functions = {seg: 'jam_time' for seg in segments}
    assert_segs_in_cost_functions(segments, cost_functions)
    test_cost_functions(links, cost_functions)

    # preparation
    #

    expanded_links = links_to_expanded_links(links, u_turns=False)
    expanded_links = fix_zone_to_road(expanded_links, links, keep_connectors=keep_connectors)
    expanded_links = expanded_links.rename(columns={'from_link': 'a', 'to_link': 'b'})
    expanded_links = expanded_links[['a', 'b', 'ntleg_penalty', time_col, 'segments']]
    # print(expanded_links)

    # reindex links to sparse indexes
    index = build_index(expanded_links[['a', 'b']].values)
    expanded_links['sparse_a'] = expanded_links['a'].apply(lambda x: index.get(x))
    expanded_links['sparse_b'] = expanded_links['b'].apply(lambda x: index.get(x))
    expanded_links['sparse_index'] = expanded_links['sparse_a']  # original link_a to add cost.
    expanded_links = expanded_links.reset_index().set_index(['sparse_a', 'sparse_b'])

    # reindex volumes
    volumes['origin_sparse'] = volumes['origin'].map(index.get)
    volumes['destination_sparse'] = volumes['destination'].map(index.get)

    # turn penalties: remove from graph.
    turn_restrictions = [(index.get(k), index.get(v)) for k, ls in turn_penalties.items() for v in ls]
    expanded_links = expanded_links[~expanded_links.index.isin(turn_restrictions)]

    # add sparse index to links
    links['sparse_index'] = links.index.map(index)
    # remove zone to road here. dont need them anymore.
    links = links[~links['sparse_index'].isnull()]
    links = links.reset_index().set_index('sparse_index')  # keep index as column
    links.index = links.index.astype(int)
    nlen = max(links.index) + 1  # use in assigment. links may drop some index because we drop zones

    # initialization time
    plinks = to_polars(links)
    links['jam_time'] = jam_time(plinks, vdf, 'flow', time_col=time_col)
    plinks = plinks.with_columns(pl.Series('jam_time', links['jam_time']))
    for seg in segments:
        links[(seg, 'cost')] = apply_segment_cost(plinks, cost_functions[seg])
        _dict = links[(seg, 'cost')].to_dict()
        expanded_links[(seg, 'cost')] = expanded_links['sparse_index'].map(_dict.get)

    # init track links
    if tracker_plugin():
        tracker_plugin.init(links_sparse_index=links.index, links_to_sparse=index, volumes=volumes)

    # those are constant. faster to precompute them
    segment_origins = {}
    segment_links_index = {}
    segment_odv = {}
    segment_targets = {}
    for seg in segments:
        segment_volumes, origins = get_sparse_volumes(volumes[volumes[seg] > 0], index)
        segment_origins[seg] = origins
        odv = segment_volumes[['origin_index', 'destination_sparse', seg]].values
        segment_odv[seg] = odv
        segment_links_index[seg] = expanded_links[expanded_links['segments'].apply(lambda x: seg in x)].index
        segment_volumes['_val'] = 0
        targets_mat = get_sparse_matrix(segment_volumes[['origin_index', 'destination_sparse', '_val']].values, index)
        segment_targets[seg] = targets_mat.astype(bool)

    relgap = np.inf
    relgap_list = []
    phi = 1  # first iteration is AON
    beta = [1.0, 0.0, 0.0]  # bfw coefficients
    print('it  |  Phi    |  Rel Gap (%)') if log else None
    # note: first iteration i == 0 is AON to initialized.
    for i in range(maxiters + 1):
        #
        # Routing and assignment
        #
        for seg in segments:
            # filter links to allowed segment
            origins = segment_origins[seg]
            odv = segment_odv[seg]
            targets = segment_targets[seg]
            segment_links = expanded_links.loc[segment_links_index[seg]]
            weight_cols = [(seg, 'cost'), 'ntleg_penalty']
            _, pred = shortest_path(segment_links, weight_cols, index, origins, targets, LIMIT, num_cores)
            # assign volume
            volumes_arr = assign_volume_on_links_parallel(odv, pred, nlen, num_cores)
            links[(seg, 'auxiliary_flow')] = volumes_arr[links.index]  # links index may be not sorted are missing
            if tracker_plugin():
                tracker_plugin.assign(odv=odv, pred=pred, seg=seg, origins=origins, it=i)

        auxiliary_flow_cols = [(seg, 'auxiliary_flow') for seg in segments] + ['base_flow']
        links['auxiliary_flow'] = links[auxiliary_flow_cols].sum(axis=1)  # for phi and relgap

        #
        # Get relGap with AON flow
        #
        if i > 0:  # Skip first iteration (AON and relgap = -inf)
            relgap = get_relgap(links, segments)
            relgap_list.append(relgap)
            print(f'{i:2}  |  {phi:.3f}  |  {relgap:.8f}') if log else None

        #
        # find Phi, and BFW auxiliary flow modification
        #
        plinks = to_polars(links)
        if i == 0:
            pass
        elif method == 'bfw':  # if biconjugate: takes the 2 last direction
            if i > 2:
                derivative = get_derivative(plinks, vdf, cost_functions, segments, time_col=time_col)
                beta = find_beta(links, phi, segments, derivative)  # this is the previous phi (phi_-1)
            links = get_bfw_auxiliary_flow(links, beta, segments)
            links['auxiliary_flow'] = links[auxiliary_flow_cols].sum(axis=1)
            plinks = plinks.with_columns(pl.Series('auxiliary_flow', links['auxiliary_flow']))
            max_phi = 1 / i**0.5  # limit search space
            phi = find_phi(plinks, segments, vdf, cost_functions, bounds=(0, max_phi), time_col=time_col)
        elif method == 'fw':
            max_phi = 1 / i**0.5  # limit search space
            phi = find_phi(plinks, segments, vdf, cost_functions, bounds=(0, max_phi), time_col=time_col)
        else:  # msa
            phi = 1 / (i + 2)

        if tracker_plugin():
            tracker_plugin.add_weights(phi, beta, i)
        #
        # Update flow on links
        #

        for seg in segments:  # track per segments
            links[(seg, 'flow')] = (1 - phi) * links[(seg, 'flow')] + (phi * links[(seg, 'auxiliary_flow')])

        flow_cols = [(seg, 'flow') for seg in segments] + ['base_flow']
        links['flow'] = links[flow_cols].sum(axis=1)

        #
        # Update Time on links
        #
        plinks = to_polars(links)
        links['jam_time'] = jam_time(plinks, vdf, 'flow', time_col=time_col)
        plinks = plinks.with_columns(pl.Series('jam_time', links['jam_time']))
        for seg in segments:
            links[(seg, 'cost')] = apply_segment_cost(plinks, cost_functions[seg])
            _dict = links[(seg, 'cost')].to_dict()
            expanded_links[(seg, 'cost')] = expanded_links['sparse_index'].map(_dict.get)

        # skip first iteration (AON asignment) as relgap in -inf
        if relgap <= tolerance:
            print('tolerance reached') if log else None
            break
    #
    # Finish: reindex back and get car_los
    #

    # drop columns
    to_drop = ['x1', 'x2', 'result', 'new_flow', 'auxiliary_flow']
    to_drop += [(seg, 's_k-1') for seg in segments]
    to_drop += [(seg, 's_k-2') for seg in segments]
    to_drop += [(seg, 'auxiliary_flow') for seg in segments]
    links = links.drop(columns=to_drop, errors='ignore')
    # go back to original indexes
    links = links.set_index(['a', 'b'])
    car_los = pd.DataFrame()
    if return_car_los:
        for seg in segments:
            # filter links to allowed segment
            segment_volumes, origins = get_sparse_volumes(volumes[volumes[seg] > 0], index)
            segment_links = expanded_links.loc[segment_links_index[seg]]
            weight_cols = [(seg, 'cost'), 'ntleg_penalty']
            temp_los = get_car_los(segment_volumes, segment_links, index, origins, weight_cols, num_cores)
            temp_los['segment'] = seg
            car_los = pd.concat([car_los, temp_los], ignore_index=True)

        # change path of links to path of nodes
        links_to_nodes = {v: k for k, v in links['index'].to_dict().items()}
        car_los['path'] = car_los['path'].apply(
            lambda ls: expanded_path_to_nodes(ls, links_to_nodes, add_zones=not keep_connectors)
        )

    return links, car_los, relgap_list
