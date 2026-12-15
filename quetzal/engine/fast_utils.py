import numpy as np
import numba as nb
import pyarrow as pa


@nb.njit(locals={'predecessors': nb.int32[:, ::1], 'i': nb.int32, 'j': nb.int32})
def get_path(predecessors, i, j, reverse=False):
    path = []
    k = j
    while k != -9999:
        path.append(k)
        k = predecessors[i, k]
    if reverse:
        return path
    else:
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
    return offsets


@nb.njit(parallel=True, cache=True)
def get_flat_path(od_list, predecessors, offsets, reverse=False) -> np.ndarray:
    # get all paths as a single flat array.
    n = len(od_list)
    total_len = offsets[-1]
    flat_paths = np.zeros(total_len, dtype=np.int32)
    for i in nb.prange(n):
        o, d = od_list[i]
        path = get_path(predecessors, o, d, reverse)
        start = offsets[i]
        for j in range(len(path)):
            flat_paths[start + j] = path[j]
    return flat_paths


def get_jagged_path(sparse_od_list: list[tuple[int, int]], predecessors, reverse: bool = False) -> pa.ListArray:
    # deconstruct predecessor and return a list of list (each od path)
    # pyArrow listArray is super optimzed and fast
    #
    # it is way faster and thread safe to fist compute the lengths of each paths and then create a single flat array of each path
    # we then have a flat_path array and an offsets array. Pyarrow support this type of list with pa.ListArray
    lengths = compute_path_lengths(sparse_od_list, predecessors)
    offsets = compute_offsets(lengths)
    flat_paths = get_flat_path(sparse_od_list, predecessors, offsets, reverse)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat_paths))


@nb.njit(parallel=True, locals={'base': nb.uint64})
def hash_paths(flat_paths, offsets):
    # FNV-1a algorithm
    # can add an offset to every value to have a different hash
    n = len(offsets) - 1
    hashes = np.empty(n, dtype=np.uint64)

    for i in nb.prange(n):
        h = np.uint64(14695981039346656037)
        for j in range(offsets[i], offsets[i + 1]):
            h ^= np.uint64(flat_paths[j])
            h *= np.uint64(1099511628211)

        hashes[i] = h

    return hashes


#
# function used in analysis model
#


def flatten_jagged_array(paths: np.ndarray, vertex_index: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    # flatten a jagged array (list of list) into a single array and its offsets
    # path is a list of list (ex df['path].to_numpy())
    # paths[i] = flat_paths[offsets[i]:offsets[i+1]]
    lengths = np.fromiter(map(len, paths), dtype=np.int32)
    offsets = np.zeros(len(paths) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(lengths)
    if vertex_index is not None:
        flat = np.fromiter((vertex_index[node] for path in paths for node in path), dtype=np.int32, count=offsets[-1])
    else:
        flat = np.concatenate(paths)
    return flat, offsets


def unflatten_array(_flat_paths: np.ndarray, _offsets: np.ndarray) -> pa.ListArray:
    # return a jagged array (list of list). can set this result as a pandas column
    # ex: df['path'] = to_pyarrow(flat_path,offsets)
    offsets = pa.array(_offsets)
    if len(_flat_paths.shape) > 1:  # for 2d array (like footpaths)
        flat_paths = pa.array(_flat_paths.ravel())
        flat_paths = pa.FixedSizeListArray.from_arrays(flat_paths, _flat_paths.shape[1])
    else:
        flat_paths = pa.array(_flat_paths)
    # for big array. need to combine the chunks first to create the ListArray
    if isinstance(flat_paths, pa.ChunkedArray):
        # must use large_string if its larger than 2Gb (2**31). large string are the same as string, but with int64 offsets.
        if flat_paths.type == pa.string():
            total_bytes = sum(chunk.nbytes for chunk in flat_paths.chunks)
            if total_bytes > 2**31 - 1:
                flat_paths = flat_paths.cast(pa.large_string())
        flat_paths = flat_paths.combine_chunks()
    return pa.ListArray.from_arrays(offsets, flat_paths)


@nb.njit()
def get_offset_from_mask(mask: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    # mask is an array of bool.
    # result new offsets for the given mask, so we can get sublist of the flat array
    new_offsets = np.zeros(len(offsets), dtype=np.int64)
    for i in range(len(offsets) - 1):
        count = 0
        for j in range(offsets[i], offsets[i + 1]):
            if mask[j]:
                count += 1
        new_offsets[i + 1] = new_offsets[i] + count

    new_offsets[-1] = mask.sum()
    return new_offsets


def dict_to_lut(d: dict[str, float], vertex_index: dict[str, int], dtype=np.float64) -> np.ndarray:
    # transform a dict to a lookup table
    lut = np.zeros(len(vertex_index) + 1, dtype=dtype)
    for k, v in d.items():
        i = vertex_index[k]
        lut[i] = v
    return lut


@nb.njit(parallel=True)
def apply_lut_and_sum(flat_paths: np.ndarray, offsets: np.ndarray, lut: np.ndarray) -> np.ndarray:
    # apply a dict (lut) and sum its result for each path of the paths  (sum per offsets)
    n = len(offsets) - 1
    total = np.zeros(n, dtype=np.float64)
    for i in nb.prange(n):
        path = flat_paths[offsets[i] : offsets[i + 1]]
        total[i] = sum(lut[path])
    return total


@nb.njit
def sum_flat_array(flat_arr: np.ndarray, offsets: np.ndarray):
    # sum for each sub_arr in the arr. (sum per offsets).
    # this is usefull when a dict is already applied on a flat_path
    n = len(offsets) - 1
    total = np.zeros(n, dtype=np.float64)
    for i in range(n):
        total[i] = sum(flat_arr[offsets[i] : offsets[i + 1]])
    return total


def remap_jagged_array(path: np.ndarray, index_vertex: dict[int, str], to_dtype='object'):
    # apply a dict to remap a jagged array
    # for example getting ['link_path'] from ['_link_path'] (int to str)
    flat, offsets = flatten_jagged_array(path)
    lut = np.zeros(len(index_vertex) + 1, dtype=to_dtype)
    for i, v in index_vertex.items():
        lut[i] = v
    return unflatten_array(lut[flat], offsets)
