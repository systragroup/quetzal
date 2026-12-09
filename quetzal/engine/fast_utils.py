import numpy as np
import numba as nb
import pyarrow as pa


@nb.njit(locals={'predecessors': nb.int32[:, ::1], 'i': nb.int32, 'j': nb.int32})
def get_path(predecessors, i, j):
    path = []
    k = j
    while k != -9999:
        path.append(k)
        k = predecessors[i, k]
    return path[::-1]


@nb.njit(parallel=True)
def compute_path_lengths(od_list, predecessors):
    # return the length of each path in predecessor.
    n = len(od_list)
    lengths = np.zeros(n, dtype=np.int32)
    for i in nb.prange(n):
        o, d = od_list[i]
        path = get_path(predecessors, o, d)
        lengths[i] = len(path)
    return lengths


def compute_offsets(lengths):
    # compute offset with lengths
    n = len(lengths)
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    total = offsets[-1]
    return offsets, total


@nb.njit(parallel=True)
def get_flat_path(od_list, predecessors, offsets, total_len) -> np.ndarray:
    # get all paths as a single flat array.
    n = len(od_list)
    flat_paths = np.zeros(total_len, dtype=np.int32)
    for i in nb.prange(n):
        o, d = od_list[i]
        path = get_path(predecessors, o, d)
        start = offsets[i]
        for j in range(len(path)):
            flat_paths[start + j] = path[j]
    return flat_paths


def get_jagged_path(sparse_od_list: list[tuple[int, int]], predecessors) -> pa.ListArray:
    # deconstruct predecessor and return a list of list (each od path)
    # pyArrow listArray is super optimzed and fast
    #
    # it is way faster and thread safe to fist compute the lengths of each paths and then create a single flat array of each path
    # we then have a flat_path array and an offsets array. Pyarrow support this type of list with pa.ListArray
    lengths = compute_path_lengths(sparse_od_list, predecessors)
    offsets, total_len = compute_offsets(lengths)
    flat_paths = get_flat_path(sparse_od_list, predecessors, offsets, total_len)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat_paths))


# def remap_int_arrow_array(arr: list[int], mapping: dict[int, str]) -> pa.Array:
#     map_keys = pa.array(list(mapping.keys()), type=pa.int32())
#     map_values = pa.array(list(mapping.values()), type=pa.string())
#     # Find index of each value in the mapping keys
#     indices = pa.compute.index_in(arr, map_keys)
#     # Take strings using these indices
#     return pa.compute.take(map_values, indices)


@nb.njit
def sum_flat_array(arr, offsets):
    n = len(offsets) - 1
    times = np.zeros(n, dtype=np.float64)
    for i in range(n):
        times[i] = sum(arr[offsets[i] : offsets[i + 1]])
    return times


@nb.njit()
def get_offset_from_mask(mask: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    new_offsets = np.zeros(len(offsets), dtype=np.int64)
    for i in range(len(offsets) - 1):
        count = 0
        for j in range(offsets[i], offsets[i + 1]):
            if mask[j]:
                count += 1

        new_offsets[i + 1] = new_offsets[i] + count

    new_offsets[-1] = mask.sum()
    return new_offsets


def jagged_to_flat(paths: np.ndarray, node_index: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    # path is a list[list]
    lengths = np.fromiter(map(len, paths), dtype=np.int64)
    offsets = np.zeros(len(paths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    if node_index is not None:
        flat = np.fromiter((node_index[node] for path in paths for node in path), dtype=np.int32, count=offsets[-1])
    else:
        flat = np.concatenate(paths)
    return flat, offsets


# to jagged
def to_pyarrow(_flat_path: np.ndarray, _offsets: np.ndarray) -> pa.ListArray:
    offsets = pa.array(_offsets)
    if len(_flat_path.shape) > 1:
        flat_path = pa.array(_flat_path.ravel())
        flat_path = pa.FixedSizeListArray.from_arrays(flat_path, _flat_path.shape[1])
    else:
        flat_path = pa.array(_flat_path)
    if type(flat_path) is pa.ChunkedArray:
        flat_path = flat_path.combine_chunks()
    return pa.ListArray.from_arrays(offsets, flat_path)


def dict_to_lut(d: dict[str, float], node_index: dict[str, int]):
    lut = np.zeros(len(node_index) + 1, dtype=np.float64)
    for k, v in d.items():
        i = node_index[k]
        lut[i] = v
    return lut


@nb.njit(parallel=True)
def apply_lut(paths: np.ndarray, offsets: np.ndarray, lut: np.ndarray):
    n = len(offsets) - 1
    times = np.zeros(n, dtype=np.float64)
    for i in nb.prange(n):
        path = paths[offsets[i] : offsets[i + 1]]
        times[i] = sum(lut[path])
    return times


def remap_jagged(path: np.ndarray, index_node: dict, to_dtype='object'):
    flat, offsets = jagged_to_flat(path)
    return to_pyarrow(np.fromiter(map(index_node.get, flat), dtype=to_dtype), offsets)
