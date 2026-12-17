import importlib
import pickle
import ast

import geopandas as gpd
import pandas as pd
import zstandard
import zlib
import pyarrow as pa


def open_file(folder: str, key: str, extension: str = 'zippedpickle'):
    filname = '%s/%s.%s' % (folder, key, extension)
    if folder.startswith('s3://'):
        import s3fs

        s3 = s3fs.S3FileSystem()
        return s3.open(filname, 'rb')
    else:
        return open(filname, 'rb')


class PickleProtocol:
    def __init__(self, level):
        self.previous = pickle.HIGHEST_PROTOCOL
        self.level = level

    def __enter__(self):
        importlib.reload(pickle)
        pickle.HIGHEST_PROTOCOL = self.level

    def __exit__(self, *exc):
        importlib.reload(pickle)
        pickle.HIGHEST_PROTOCOL = self.previous


def pickle_protocol(level):
    return PickleProtocol(level)


def to_zippedpickle(frame, filepath, pickle_protocol_level=4, complevel=-1):
    with pickle_protocol(pickle_protocol_level):
        buffer = pickle.dumps(frame)
        smallbuffer = zstandard.ZstdCompressor(level=complevel).compress(buffer)
        with open(filepath, 'wb') as file:
            file.write(smallbuffer)


def to_parquet(df: pd.DataFrame, filepath: str, complevel=6):
    df.to_parquet(filepath, compression='zstd', compression_level=complevel)


def _parse_parquet_columns(col):
    # tuple columns are encore as string in parquet restore to tuple. "('bus','utility')" => ('bus','utility')
    try:
        return ast.literal_eval(col)
    except (ValueError, SyntaxError):
        return col


def _get_parquet_columns(df):
    valid = []
    not_valid = []
    for col in df.columns:
        try:
            pa.array(df[col])
            valid.append(col)
        except (pa.ArrowException, TypeError, ValueError):
            not_valid.append(col)
    return valid, not_valid


def to_parquet_or_zippedpickle(frame, filepath, pickle_protocol_level=4, complevel=-1):
    # for each frame. export to parquet columns that are compatible and to zippepickle the rest. (los split to los.parquet and los.zippedpickle)
    # export anything that is not a frame to zippickle.
    if isinstance(frame, pd.DataFrame | gpd.GeoDataFrame):
        valids, not_valid = _get_parquet_columns(frame)
        if len(valids) > 0:
            to_parquet(frame[valids], filepath + '.parquet', complevel=complevel)
        if len(not_valid) > 0:
            to_zippedpickle(
                frame[not_valid],
                filepath + '.zippedpickle',
                pickle_protocol_level,
                complevel=complevel,
            )
    else:
        to_zippedpickle(
            frame,
            filepath + '.zippedpickle',
            pickle_protocol_level,
            complevel=complevel,
        )
    return filepath


def read_zippedpickle(folder, key):
    with open_file(folder, key, 'zippedpickle') as file:
        buffer = file.read()
        try:
            decompressor = zstandard.ZstdDecompressor()
            bigbuffer = decompressor.decompress(buffer)
        except Exception:
            # error reading using zstd, trying with zlib
            bigbuffer = zlib.decompress(buffer)

        return pickle.loads(bigbuffer)


def read_parquet(folder: str, key: str):
    df = None
    try:
        df = pd.read_parquet(f'{folder}/{key}.parquet')
        df.columns = [_parse_parquet_columns(col) for col in df.columns]
    except FileNotFoundError:
        pass
    try:
        pickle_data = read_zippedpickle(folder, key)
    except FileNotFoundError:
        # no pickle. we return parquet dataframe
        return df
    # merge parquet df to pickle df. This ensure we keep geoDataframe (parquet is only pandas)
    if df is not None:
        order = [*df.columns, *pickle_data.columns]
        pickle_data[df.columns] = df
        pickle_data = pickle_data[order]
    # return pickle data or pickle df merge with parquet df
    return pickle_data
