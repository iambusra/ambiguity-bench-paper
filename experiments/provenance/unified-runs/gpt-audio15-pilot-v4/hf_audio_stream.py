"""Read pinned HF audio through HTTP ranges, without a local dataset cache."""
import hashlib


class HFAudioStream:
    def __init__(self, repo, revision, max_group_bytes=256*1024**2, max_clip_bytes=32*1024**2):
        self.repo, self.revision = repo, revision
        self.max_group_bytes, self.max_clip_bytes = max_group_bytes, max_clip_bytes
        self._filesystem = None
        self._path = self._handle = self._parquet = self._group = self._table = None

    def close(self):
        self._table = None
        self._group = None
        try:
            if self._parquet is not None:
                self._parquet.close()
        finally:
            self._parquet = None
            if self._handle is not None:
                self._handle.close()
            self._handle = self._path = None

    def _open(self, path):
        if self._path == path:
            return
        self.close()
        if path.startswith('/') or '..' in path.split('/'):
            raise ValueError('Invalid HF audio locator')
        from huggingface_hub import HfFileSystem
        import pyarrow.parquet as pq
        if self._filesystem is None:
            self._filesystem = HfFileSystem()
        remote = f'datasets/{self.repo}@{self.revision}/{path}'
        # A seekable HTTP-range file with no fsspec byte cache or HF blob download.
        self._handle = self._filesystem.open(remote, 'rb', block_size=1024**2, cache_type='none')
        try:
            self._parquet = pq.ParquetFile(self._handle, pre_buffer=False, buffer_size=0)
        except BaseException:
            self.close()
            raise
        self._path = path

    def read(self, row):
        locator = row['audio_locator']
        if locator['format'] != 'parquet_row':
            raise ValueError('Unsupported streaming audio locator')
        if not 0 < row['audio_bytes'] <= self.max_clip_bytes:
            raise ValueError('Recording exceeds configured streaming clip bound')
        index = locator['row_index']
        if type(index) is not int or index < 0:
            raise ValueError('Invalid Parquet row index')
        self._open(locator['path'])
        start = 0
        for number in range(self._parquet.metadata.num_row_groups):
            group = self._parquet.metadata.row_group(number)
            if index < start + group.num_rows:
                break
            start += group.num_rows
        else:
            raise ValueError('Audio row index outside pinned Parquet file')
        if self._group != number:
            # Drop the previous group BEFORE reading another: one bounded group in RAM.
            self._table = None
            self._group = None
            columns = [group.column(i) for i in range(group.num_columns)
                       if group.column(i).path_in_schema.split('.')[0] == 'audio']
            if not columns or sum(c.total_uncompressed_size for c in columns) > self.max_group_bytes:
                raise ValueError('Audio row group exceeds configured streaming RAM bound; no file download attempted')
            table = self._parquet.read_row_group(number, columns=['audio'], use_threads=False)
            if table.nbytes > self.max_group_bytes:
                raise ValueError('Decoded audio row group exceeds configured streaming RAM bound')
            self._table, self._group = table, number
        data = self._table['audio'][index-start].as_py()['bytes']
        if not isinstance(data, bytes) or len(data) != row['audio_bytes'] or hashlib.sha256(data).hexdigest() != row['audio_sha256']:
            raise ValueError('Streamed audio source byte/hash mismatch')
        return data


class AudioBytes:
    """Path-like input for hosted/local adapters that already read encoded bytes."""
    def __init__(self, data):
        self.data = data

    def read_bytes(self):
        return self.data

    def __str__(self):
        # Templates use this as an audio placeholder; processors receive the waveform.
        return 'clip.wav'
