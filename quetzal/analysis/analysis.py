import numpy as np
import pandas as pd
from quetzal.analysis import on_demand
from quetzal.engine.fast_utils import (
    unflatten_array,
    get_offset_from_mask,
    flatten_jagged_array,
    dict_to_lut,
    apply_lut_and_sum,
    sum_flat_array,
    remap_jagged_array,
)
from quetzal.engine.pathfinder_utils import sparse_matrix

from tqdm import tqdm


def tp_summary(links, shared):
    links = links.copy()
    links['index'] = links.index
    line_link_dict = links.groupby('trip_id')['index'].agg(lambda s: set(s)).to_dict()
    line_list = list(line_link_dict.keys())
    link_set = set(links['index'])

    df = shared.copy()

    for key, value in line_link_dict.items():
        df[key] = df['path'].apply(lambda p: bool(len(value.intersection(p)))) * df['volume_pt']

    # walk
    df['all_walk'] = df['path'].apply(lambda p: len(link_set.intersection(p)) == 0)
    df['transfer'] = df.loc[:, line_list].astype(bool).T.sum()
    df['exclusivity'] = 1 / df['transfer']
    # we do not want to reach infinite exclusivity rates where no line is used
    df.loc[df['transfer'] == 0, 'exclusivity'] = 0

    def average_value(line, column):
        try:
            return np.average(df[column], weights=df[line])
        except ZeroDivisionError:  # Weights sum to zero, can't be normalized
            return 0

    # transfer
    transfers = pd.Series([average_value(line, 'transfer') for line in line_list], index=line_list)
    exclusivities = pd.Series([average_value(line, 'exclusivity') for line in line_list], index=line_list)
    right = pd.DataFrame({'transfer': transfers, 'exclusivity': exclusivities})

    # boardings
    lines = pd.DataFrame(df[line_list].sum().sort_index(), columns=['boardings'])

    # passenger_km
    links['passenger_km'] = links['load'] * links['length'] / 1000

    grouped = links.groupby(['trip_id'])

    sums = grouped[['passenger_km', 'length', 'time']].sum()
    firsts = grouped[['line_color']].first()
    means = links.groupby('trip_id')[['headway', 'load']].mean()
    maxs = links.groupby('trip_id')[['load']].max()

    lines = pd.concat(
        [lines, sums, firsts, means.rename(columns={'load': 'mean_load'}), maxs.rename(columns={'load': 'max_load'})],
        axis=1,
    )

    lines = pd.concat([lines, right], axis=1)

    lines[['name']] = pd.DataFrame([s.split('_')[0] for s in lines.index], index=lines.index)
    lines['color'] = lines['line_color']
    return lines


def analysis_path(path, vertex_type):
    boarding_links = []
    alighting_links = []
    boardings = []
    alightings = []
    node_path = []
    link_path = []
    footpaths = []
    ntlegs = []

    for i in range(1, len(path) - 1):
        from_node = path[i - 1]
        node = path[i]
        to_node = path[i + 1]

        from_vtype = vertex_type.get(from_node)
        vtype = vertex_type.get(node)
        to_vtype = vertex_type.get(to_node)

        if vtype == 'link':
            link_path.append(node)
            if to_vtype != 'link':
                alighting_links.append(node)
            if from_vtype != 'link':
                boarding_links.append(node)
        elif vtype == 'node':
            node_path.append(node)
            if from_vtype == 'link':
                alightings.append(node)
            elif from_vtype == 'centroid':
                ntlegs.append((from_node, node))
            elif from_vtype == 'node':
                footpaths.append((from_node, node))
            if to_vtype == 'link':
                boardings.append(node)
            elif to_vtype == 'centroid':
                ntlegs.append((node, to_node))

    transfers = [n for n in boardings if n in alightings]
    to_return = {
        'boardings': boardings,
        'alightings': alightings,
        'node_path': node_path,
        'link_path': link_path,
        'footpaths': footpaths,
        'ntlegs': ntlegs,
        'transfers': transfers,
        'boarding_links': boarding_links,
        'alighting_links': alighting_links,
    }
    return to_return


def path_analysis_od_matrix(
    od_matrix,
    links,
    vertex,
    agg={'link_path': ['time', 'length']},
):
    vertex_type: dict[str, str] = {}
    for vtype, vset in vertex.items():
        for v in vset:
            vertex_type[v] = vtype
    link_dict = links.to_dict()

    analysis_path_list = [analysis_path(p, vertex_type) for p in tqdm(list(od_matrix['path']), desc='path_analysis')]

    analysis_path_dataframe = pd.DataFrame(analysis_path_list, index=od_matrix.index)

    df = pd.concat([od_matrix, analysis_path_dataframe], axis=1)
    df['all_walk'] = df['link_path'].apply(lambda p: len(p) == 0)
    df['ntransfers'] = df['boarding_links'].apply(lambda x: max(len(x) - 1, 0))

    for key, extensive_columns in agg.items():
        for column in extensive_columns:
            column_dict = link_dict[column]
            df[column + '_' + key] = df[key].apply(lambda p: sum([column_dict[i] for i in p]))
    return df


def fast_analysis_path(flat_paths, offsets, vertex_type_lut, to_skip: list[str] = []):
    # add to return list
    _vtypes = vertex_type_lut[flat_paths]
    nodes = flat_paths[1:-1]
    from_nodes = flat_paths[:-2]

    vtypes = _vtypes[1:-1]
    from_vtypes = _vtypes[:-2]
    to_vtypes = _vtypes[2:]

    is_node = np.zeros_like(nodes, dtype=np.bool)
    is_link = np.zeros_like(nodes, dtype=np.bool)

    next_is_link = np.zeros_like(nodes, dtype=np.bool)
    prev_is_link = np.zeros_like(nodes, dtype=np.bool)
    prev_is_node = np.zeros_like(nodes, dtype=np.bool)
    is_node[np.where(vtypes == 1)] = True  # current node
    is_link[np.where(vtypes == 2)] = True  # current link

    next_is_link[np.where(to_vtypes == 2)] = True  # to link
    prev_is_link[np.where(from_vtypes == 2)] = True  # from link
    prev_is_node[np.where(from_vtypes == 1)] = True  # from node

    prev_is_zone = np.zeros_like(nodes, dtype=np.bool)
    prev_is_zone[np.where(from_vtypes == 0)] = True
    # dict with all paths to add to the los
    los = {}
    if 'boardings' not in to_skip:
        mask = is_node & next_is_link
        los['_boardings'] = unflatten_array(nodes[mask], get_offset_from_mask(mask, offsets))
    if 'alightings' not in to_skip:
        mask = is_node & prev_is_link
        los['_alightings'] = unflatten_array(nodes[mask], get_offset_from_mask(mask, offsets))
    if 'transfers' not in to_skip:
        mask = is_node & next_is_link & prev_is_link
        los['_transfers'] = unflatten_array(nodes[mask], get_offset_from_mask(mask, offsets))
    if 'node_path' not in to_skip:
        mask = is_node
        los['_node_path'] = unflatten_array(nodes[mask], get_offset_from_mask(mask, offsets))
    if 'link_path' not in to_skip:
        mask = is_link
        los['_link_path'] = unflatten_array(nodes[mask], get_offset_from_mask(mask, offsets))
    if 'boarding_links' not in to_skip:
        mask = is_link & ~prev_is_link
        los['_boarding_links'] = unflatten_array(nodes[mask], get_offset_from_mask(mask, offsets))
    if 'alighting_links' not in to_skip:
        mask = is_link & ~next_is_link
        los['_alighting_links'] = unflatten_array(nodes[mask], get_offset_from_mask(mask, offsets))
    if 'footpaths' not in to_skip:
        mask = is_node & prev_is_node
        los['_footpaths'] = unflatten_array(
            np.column_stack([from_nodes[mask], nodes[mask]]), get_offset_from_mask(mask, offsets)
        )
    return los


def fast_path_analysis_od_matrix(
    los: pd.DataFrame, vertex_index: dict[str, int], vertex: dict[int, set[str]], to_skip=[]
):

    vertex_type_lut = np.zeros(len(vertex_index), dtype=np.int8)
    for vtype, vset in vertex.items():
        for v in vset:
            vertex_type_lut[vertex_index[v]] = vtype

    if '_path' not in los.columns:  # reindex path
        flat_paths, offsets = flatten_jagged_array(los['path'].to_numpy(), vertex_index)
        los['_path'] = unflatten_array(flat_paths, offsets)
    else:
        flat_paths, offsets = flatten_jagged_array(los['_path'].to_numpy())

    analysis_path_list = fast_analysis_path(flat_paths, offsets, vertex_type_lut, to_skip)

    for key, item in analysis_path_list.items():
        los[key] = item

    los['all_walk'] = los['_link_path'].apply(lambda p: len(p) == 0)
    los['ntransfers'] = los['_boarding_links'].apply(lambda x: max(len(x) - 1, 0))
    return los


def analysis_pt_time(
    pt_los,
    links,
    access,
    footpaths,
    boarding_time: float | None = None,
    link_time_col='time',
    waiting_time_expr='headway / 2',
):

    d = access.set_index(['a', 'b'])['time'].to_dict()
    _access_time = pt_los['ntlegs'].apply(lambda ls: sum([d[t] for t in ls]))

    d = footpaths.set_index(['a', 'b'])['time'].to_dict()
    _footpath_time = pt_los['footpaths'].apply(lambda ls: sum([d[t] for t in ls]))

    d = links[link_time_col].to_dict()
    _in_vehicle_time = pt_los['link_path'].apply(lambda ls: sum([d[t] for t in ls]))
    d = links.eval(waiting_time_expr).to_dict()
    _waiting_time = pt_los['boarding_links'].apply(lambda ls: sum([d[t] for t in ls]))

    if 'boarding_time' in links.columns:
        d = links['boarding_time'].to_dict()
        _boarding_time = pt_los['boarding_links'].apply(lambda ls: sum([d[t] for t in ls]))
    else:
        assert boarding_time, 'boarding_time should be specified if its not in links.columns'
        _boarding_time = pt_los['boarding_links'].apply(lambda t: len(t) * boarding_time)

    return {
        'access_time': _access_time,
        'footpath_time': _footpath_time,
        'in_vehicle_time': _in_vehicle_time,
        'waiting_time': _waiting_time,
        'boarding_time': _boarding_time,
    }


def fast_analysis_pt_time(
    pt_los,
    links,
    access,
    footpaths,
    vertex_index,
    boarding_time: float | None = None,
    link_time_col='time',
    waiting_time_expr='headway / 2',
):
    # anything not a footpath is 0 in the sparse matrix
    paths, offsets = flatten_jagged_array(pt_los['_path'].values)
    sparse, _ = sparse_matrix(footpaths[['a', 'b', 'time']].values, vertex_index)
    arr = np.asarray(sparse[paths[:-1], paths[1:]]).reshape(-1)
    _footpath_time = sum_flat_array(arr, offsets)

    # only first 2 and last 2 nodes are ntlegs. but we can check everything as the
    # anything not a connector is 0 in the sparse matrix
    sparse, _ = sparse_matrix(access[['a', 'b', 'time']].values, vertex_index)
    arr = np.asarray(sparse[paths[:-1], paths[1:]]).reshape(-1)
    _access_time = sum_flat_array(arr, offsets)

    _dict = links[link_time_col].to_dict()
    lut = dict_to_lut(_dict, vertex_index)
    paths, offsets = flatten_jagged_array(pt_los['_link_path'].values)
    _in_vehicle_time = apply_lut_and_sum(paths, offsets, lut)

    _dict = links.eval(waiting_time_expr).to_dict()
    lut = dict_to_lut(_dict, vertex_index)
    paths, offsets = flatten_jagged_array(pt_los['_boarding_links'].values)
    _waiting_time = apply_lut_and_sum(paths, offsets, lut)

    if 'boarding_time' in links.columns:
        _dict = links['boarding_time'].to_dict()
        lut = dict_to_lut(_dict, vertex_index)
        paths, offsets = flatten_jagged_array(pt_los['_boarding_links'].values)
        _boarding_time: np.ndarray = apply_lut_and_sum(paths, offsets, lut)
    else:
        assert boarding_time, 'boarding_time should be specified if its not in links.columns'
        _boarding_time = pt_los['_boarding_links'].apply(lambda t: len(t) * boarding_time)

    return {
        'access_time': _access_time,
        'footpath_time': _footpath_time,
        'in_vehicle_time': _in_vehicle_time,
        'waiting_time': _waiting_time,
        'boarding_time': _boarding_time,
    }


def volume_analysis_od_matrix(od_matrix):
    df = od_matrix.copy()

    df['volume_car'] = df['volume'] - df['volume_pt']
    df['volume_walk'] = df['volume_pt'] * df['all_walk'].astype(int)
    df['volume_pt'] = df['volume_pt'] * (1 - df['all_walk'].astype(int))

    df['volume_duration_car'] = df['volume_car'] * df['duration_car']
    df['volume_duration_pt'] = df['volume_pt'] * df['duration_pt']

    df['volume_distance_car'] = df['volume_car'] * df['distance_car']
    df['volume_distance_pt'] = df['volume_pt'] * df['distance_pt']

    df['pivot'] = np.ones(len(df))
    return df


def analysis_od_matrix(od_matrix, links, nodes, centroids):
    paod_matrix = path_analysis_od_matrix(od_matrix, links, nodes, centroids)
    return volume_analysis_od_matrix(paod_matrix)


def analysis_tp_summary(lines, period_duration=1):
    lines = lines.copy()
    lines['vehicles'] = 1 / lines['headway'] * period_duration
    lines['exclusive_passenger'] = lines['boardings'] * lines['exclusivity']
    lines['vehicles_distance'] = lines['vehicles'] * lines['length'] / 1000
    return lines


def economic_series(od_stack, lines, period_length=1):
    df = pd.concat(
        [
            od_stack[
                [
                    'volume',
                    'volume_pt',
                    'volume_car',
                    'volume_walk',
                    'volume_duration_car',
                    'volume_duration_pt',
                    'volume_distance_car',
                    'volume_distance_pt',
                ]
            ].sum(),
            lines[['boardings', 'passenger_km', 'vehicles', 'exclusive_passenger', 'vehicles_distance']].sum(),
        ]
    )
    return df


def remap_paths(paths: pd.Series, index_vertex: dict):
    return remap_jagged_array(paths.to_numpy(), index_vertex)


# function definition
checkpoint_demand = on_demand.checkpoint_demand
