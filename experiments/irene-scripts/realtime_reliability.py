"""Offline candidate for resumable Realtime collection; contains no launcher.

The qualified adapter, prompts, audio conversion and parser stay unchanged.
Socket observation preserves transport evidence that the old adapter discarded.
Each attempt has immutable start/response files. Canonical answers are created
only after their response journal is durable, and are never replaced.
"""
from contextlib import contextmanager
import copy
import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import sys


class NeedsReview(RuntimeError):
    pass


class StorageUnavailable(RuntimeError):
    pass


class CallLimit(RuntimeError):
    pass


class CircuitOpen(RuntimeError):
    pass


TRANSIENT_ERRNOS = {errno.ECONNRESET, errno.ECONNREFUSED, errno.ECONNABORTED,
                    errno.ETIMEDOUT, errno.ENETUNREACH, errno.EHOSTUNREACH,
                    errno.EPIPE, errno.ENETDOWN}
STORAGE_ERRNOS = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN,
                 errno.EBUSY, errno.EINTR}
TRANSPORT_TYPES = {'TimeoutError', 'WebSocketTimeoutException',
                   'WebSocketConnectionClosedException', 'ConnectionResetError',
                   'ConnectionAbortedError', 'ConnectionRefusedError',
                   'BrokenPipeError', 'WebSocketAddressException'}
POLICY = {'name': 'realtime-resumable-candidate-v1', 'max_attempts': 3,
          'max_uncertain_repeats': 1, 'max_extra_attempts': 20,
          'max_consecutive_exhausted': 3, 'delays': [2, 5],
          'input_attempts': 3, 'storage_attempts': 3}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def _publish(path, payload, exclusive):
    """One atomic publish. Retrying the same bytes is idempotent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise NeedsReview('Immutable record already exists with different contents: ' + str(path))
        else:
            os.replace(temporary, path)
        # Do not claim durability before the directory entry is flushed.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def write(path, value, *, exclusive=False):
    payload = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    for attempt in range(POLICY['storage_attempts']):
        try:
            _publish(path, payload, exclusive)
            return
        except OSError as error:
            if error.errno not in STORAGE_ERRNOS or attempt + 1 == POLICY['storage_attempts']:
                raise StorageUnavailable('Could not commit ' + str(path) + '; no further API calls allowed') from error
            time.sleep(POLICY['delays'][attempt])


def transient_exception(error):
    """Use status/errno evidence as well as websocket-client's error classes."""
    code = getattr(error, 'status_code', None)
    if code is not None:
        return code in (408, 429, 500, 502, 503, 504)
    return (isinstance(error, TimeoutError) or type(error).__name__ in TRANSPORT_TYPES
            or isinstance(error, OSError) and error.errno in TRANSIENT_ERRNOS)


class _ObservedSocket:
    def __init__(self, connection, observation):
        self.connection, self.observation = connection, observation

    def _call(self, method, *args):
        try:
            result = getattr(self.connection, method)(*args)
        except Exception as error:
            self.observation.update(kind='exception', error_type=type(error).__name__,
                                    retryable=transient_exception(error))
            if isinstance(error, OSError):
                self.observation['errno'] = error.errno
            raise
        if method == 'recv' and result in ('', b''):
            self.observation.update(kind='connection_closed', retryable=True)
        return result

    def send(self, value):
        return self._call('send', value)

    def recv(self):
        return self._call('recv')

    def settimeout(self, value):
        return self._call('settimeout', value)

    def close(self):
        # Closing after a completed response must not overwrite failure evidence.
        return self.connection.close()


@contextmanager
def observe_connections(websocket, observation):
    """One sequential worker owns this scope; never changes model events."""
    original = websocket.create_connection

    def connect(*args, **kwargs):
        try:
            connection = original(*args, **kwargs)
        except Exception as error:
            observation.update(kind='handshake' if getattr(error, 'status_code', None) else 'exception',
                               error_type=type(error).__name__, retryable=transient_exception(error))
            if getattr(error, 'status_code', None) is not None:
                observation['http_status'] = error.status_code
            if isinstance(error, OSError):
                observation['errno'] = error.errno
            raise
        return _ObservedSocket(connection, observation)

    websocket.create_connection = connect
    try:
        yield
    finally:
        websocket.create_connection = original


class ObservedRealtime:
    def __init__(self, adapter):
        self.adapter = adapter

    def __call__(self, *args):
        import websocket
        observation = {}
        with observe_connections(websocket, observation):
            response = self.adapter(*args)
        # The qualified adapter is deliberately unchanged. Retain its synthetic
        # status, and store the actual handshake evidence separately.
        if observation:
            response = dict(response, transport_observation=observation)
        return response


def failure_kind(response):
    """A final model answer is never retried, regardless of correctness."""
    raw = response.get('raw') or {}
    done = (raw.get('response_done') or {}).get('response') or {}
    if done.get('status') in ('completed', 'incomplete', 'cancelled'):
        return None if response.get('http_status', 200) == 200 else 'fatal'
    if done.get('status') == 'failed':
        error = (done.get('status_details') or {}).get('error') or {}
        if error.get('type') == 'server_error' and not done.get('output'):
            return 'uncertain'  # Even zero/missing reported usage is not a billing guarantee.
        return 'fatal'
    if response.get('http_status', 200) == 200:
        return None
    error = raw.get('error') or {}
    if error:
        if error.get('code') in ('insufficient_quota', 'invalid_api_key'):
            return 'fatal'
        transient = error.get('type') in ('server_error', 'rate_limit_error') or error.get('code') in (
            'server_error', 'rate_limit_exceeded')
    else:
        observed = response.get('transport_observation') or {}
        if observed:
            transient = observed.get('retryable') is True
        else:
            # Legacy receipts retain only these guarded pre-request outcomes.
            transient = (response.get('http_status_origin') == 'synthetic stop signal for WebSocket error'
                         and response.get('validation_error') is None
                         and response.get('error_type') in TRANSPORT_TYPES)
    if not transient:
        return 'fatal'
    if response.get('request_outcome') == 'not_started' and response.get('error_phase') in ('connect', 'configure'):
        return 'safe'
    return 'uncertain'


def fetch_input(fetch, on_retry=None):
    """Retry transient HF reads before creating any billable attempt record."""
    for attempt in range(POLICY['input_attempts']):
        try:
            return fetch()
        except Exception as error:
            code = getattr(getattr(error, 'response', None), 'status_code', None)
            transient = transient_exception(error) or code in (408, 429, 500, 502, 503, 504)
            # requests timeouts/connection errors need not inherit OSError.
            transient |= type(error).__name__ in ('ReadTimeout', 'ConnectTimeout', 'ConnectionError')
            if not transient or attempt + 1 == POLICY['input_attempts']:
                raise
            if on_retry is not None:
                on_retry()
            time.sleep(POLICY['delays'][attempt])


class RequestRunner:
    """Must be held under the worker's exclusive lock for its entire lifetime."""
    def __init__(self, directory, *, allow_uncertain=False, max_calls=None, carried_extra=0):
        self.directory = Path(directory)
        if type(allow_uncertain) is not bool or (max_calls is not None and
                (type(max_calls) is not int or max_calls < 1)):
            raise ValueError('Invalid uncertainty/call limit policy')
        self.allow_uncertain = allow_uncertain
        self.max_calls = max_calls
        self.calls = 0
        self.consecutive_exhausted = 0
        self.budget_path = self.directory / 'reliability-budget.json'
        config = {'policy': POLICY, 'allow_uncertain': allow_uncertain, 'max_calls': max_calls}
        if self.budget_path.exists():
            self.budget = read(self.budget_path)
            if self.budget['config'] != config:
                raise NeedsReview('Retry/call policy changed while resuming')
            if any(type(self.budget.get(key)) is not int or self.budget[key] < 0
                   for key in ('reserved_calls', 'extra_attempts', 'consecutive_exhausted')):
                raise NeedsReview('Invalid saved retry budget')
            if self.budget['extra_attempts'] > POLICY['max_extra_attempts']:
                raise NeedsReview('Saved retry budget exceeds policy')
        else:
            if type(carried_extra) is not int or not 0 <= carried_extra <= POLICY['max_extra_attempts']:
                raise ValueError('Invalid inherited retry budget')
            self.budget = {'config': config, 'extra_attempts': carried_extra,
                           'reserved_calls': 0, 'consecutive_exhausted': 0, 'exhausted_keys': []}
            write(self.budget_path, self.budget, exclusive=True)
        self.consecutive_exhausted = self.budget.get('consecutive_exhausted', 0)

    def _reserve(self, repeat):
        if self.max_calls is not None and self.budget['reserved_calls'] >= self.max_calls:
            raise CallLimit('Durable API call cap reached; no request sent')
        if repeat and self.budget['extra_attempts'] >= POLICY['max_extra_attempts']:
            raise CallLimit('Durable extra-attempt budget reached; no request sent')
        value = copy.deepcopy(self.budget)
        value['reserved_calls'] += 1
        value['extra_attempts'] += int(repeat)
        write(self.budget_path, value)
        self.budget = value

    def _exhausted(self, key):
        keys = self.budget.setdefault('exhausted_keys', [])
        if key in keys:
            return
        keys.append(key)
        self.consecutive_exhausted += 1
        self.budget['consecutive_exhausted'] = self.consecutive_exhausted
        write(self.budget_path, self.budget)

    def _commit(self, path, receipt):
        write(path, receipt, exclusive=True)
        if self.consecutive_exhausted:
            self.consecutive_exhausted = 0
            self.budget['consecutive_exhausted'] = 0
            write(self.budget_path, self.budget)
        return receipt

    def _fatal(self, key, receipt):
        raw = receipt.get('raw') or {}
        done = (raw.get('response_done') or {}).get('response') or {}
        diagnostic = {name: receipt.get(name) for name in ('error_type', 'error_phase', 'validation_error',
                      'request_outcome', 'http_status', 'transport_observation')}
        diagnostic.update(request_id=key, provider_error=raw.get('error'), status_details=done.get('status_details'))
        try:
            write(self.directory / 'last-error.json', diagnostic)
        except StorageUnavailable:
            pass
        print('Retained request error: ' + json.dumps(diagnostic, sort_keys=True), file=sys.stderr, flush=True)
        raise NeedsReview('Fatal API/configuration error retained: ' + key)

    def run(self, identity, fetch, provider, parse, *, prior=None, reset_input=None):
        key = digest(identity)
        canonical = self.directory / 'receipts' / (key + '.json')
        if canonical.exists():
            receipt = read(canonical)
            if receipt.get('request_identity') != identity or receipt.get('status') not in ('ok', 'invalid_output'):
                raise NeedsReview('Existing canonical receipt is not an immutable final answer: ' + key)
            return receipt
        folder = self.directory / 'reliability-attempts' / key
        starts = sorted(folder.glob('*.started.json'))
        if [p.name for p in starts] != [f'{i:03d}.started.json' for i in range(1, len(starts) + 1)]:
            raise NeedsReview('Attempt numbering has a gap: ' + key)
        if any(not (folder / (p.name.split('.')[0] + '.started.json')).exists()
               for p in folder.glob('*.response.json')):
            raise NeedsReview('Response journal has no matching attempt: ' + key)
        prior_count = 1 if prior else 0
        uncertain_repeats = 0
        latest_kind = None
        if prior:
            reasons = {'transport_failed_before_response_create': 'safe',
                       'uncertain_after_response_create': 'uncertain',
                       'terminal_server_error_zero_reported_usage': 'uncertain'}
            if prior.get('reason') not in reasons:
                raise NeedsReview('Imported failure was not reviewed as retryable')
            latest_kind = reasons[prior['reason']]
        for number, path in enumerate(starts, 1):
            started = read(path)
            if started.get('request_identity') != identity:
                raise NeedsReview('Attempt identity changed: ' + key)
            uncertain_repeats += int(started.get('repeat_after_uncertain', False))
            response_path = folder / f'{number:03d}.response.json'
            if not response_path.exists():
                if number != len(starts):
                    raise NeedsReview('An earlier attempt has no response: ' + key)
                latest_kind = 'uncertain'
                break
            receipt = read(response_path)
            if receipt.get('request_identity') != identity:
                raise NeedsReview('Response journal identity changed: ' + key)
            if receipt['status'] in ('ok', 'invalid_output'):
                return self._commit(canonical, receipt)
            latest_kind = failure_kind(receipt)
        if latest_kind == 'fatal':
            self._fatal(key, receipt)
        if self.consecutive_exhausted >= POLICY['max_consecutive_exhausted']:
            raise CircuitOpen('Consecutive transient failures exhausted; no next request sent')
        used = prior_count + len(starts)
        audio = None
        while used < POLICY['max_attempts']:
            repeat = used > 0
            if latest_kind == 'uncertain' and not self.allow_uncertain:
                raise NeedsReview('Uncertain attempt requires review; no duplicate call sent: ' + key)
            if latest_kind == 'uncertain' and uncertain_repeats >= POLICY['max_uncertain_repeats']:
                self._exhausted(key)
                return {'status': 'unresolved', 'request_identity': identity, 'reason': 'uncertain_repeat_limit'}
            if repeat and self.budget['extra_attempts'] >= POLICY['max_extra_attempts']:
                return {'status': 'unresolved', 'request_identity': identity, 'reason': 'retry_budget'}
            if self.max_calls is not None and self.budget['reserved_calls'] >= self.max_calls:
                raise CallLimit('Durable API call cap reached; no input read or request sent')
            if audio is None:
                audio = fetch_input(fetch, reset_input)
            # Reserve budget and persist the start marker before invoking the
            # provider. A crash may consume an unused slot, never an extra call.
            self._reserve(repeat)
            number = len(starts) + 1
            started = {'request_identity': identity, 'started_at': time.time(),
                       'repeat_after_uncertain': latest_kind == 'uncertain'}
            write(folder / f'{number:03d}.started.json', started, exclusive=True)
            starts.append(folder / f'{number:03d}.started.json')
            uncertain_repeats += int(started['repeat_after_uncertain'])
            self.calls += 1
            try:
                response = provider(audio)
            except Exception as error:
                # Preserve only the class: exception messages can contain keys.
                response = {'answer': '', 'finished': False, 'http_status': 400,
                            'http_status_origin': 'client execution error',
                            'error_type': type(error).__name__, 'request_outcome': 'uncertain',
                            'raw': {}}
            receipt = dict(response, request_identity=identity, started_at=started['started_at'],
                           completed_at=time.time())
            receipt['prepared_audio_sha256'] = (hashlib.sha256(audio[0].read_bytes()).hexdigest()
                if isinstance(audio, tuple) and audio[0] is not None else None)
            # Retain the qualified parser's decision; never regenerate an
            # invalid answer, a wrong answer or an incomplete model response.
            kind = failure_kind(receipt)
            if receipt.get('model_version') not in (None, 'gpt-realtime-2.1'):
                kind = 'fatal'
                receipt['validation_error'] = 'Provider model version changed'
            receipt['status'] = ('api_error' if kind else
                                 'ok' if receipt.get('finished') and parse(receipt) else 'invalid_output')
            write(folder / f'{number:03d}.response.json', receipt, exclusive=True)
            if kind is None:
                return self._commit(canonical, receipt)
            if kind == 'fatal':
                self._fatal(key, receipt)
            latest_kind = kind
            used += 1
            if used < POLICY['max_attempts']:
                time.sleep(POLICY['delays'][min(used - 1, 1)])
        self._exhausted(key)
        return {'status': 'unresolved', 'request_identity': identity, 'reason': 'transport_attempts_exhausted'}


def run_partition(full, output, index, *, max_calls=None, allow_uncertain=False, carried_extra=0,
                  prior=None, pause_after_calls=None, validated_saved=None, case_keys=None,
                  on_progress=None):
    """Run under a pinned snapshot; optional cache was validated by this job.

    The caller must hold its workflow lock when passing validated_saved. This
    avoids rereading imported immutable receipts between pause/resume phases.
    """
    import fcntl
    from types import SimpleNamespace
    output = Path(output)
    control = full.verify_snapshot(output)
    checksum = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if control['source_sha256'].get('realtime_reliability.py') != checksum:
        raise NeedsReview('Candidate recovery source is not recorded in the frozen snapshot')
    if pause_after_calls is not None and (type(pause_after_calls) is not int or pause_after_calls < 1):
        raise ValueError('Invalid per-invocation pause limit')
    selection, cases = full.selected()
    manifest = full.full_manifest(selection)
    count = control['workers_per_model']
    if not 0 <= index < count:
        raise ValueError('Invalid worker index')
    root = full.workers.worker_root(output, index)
    directory = root / full.MODEL
    if (read(root / 'selection.json') != selection or read(directory / 'manifest.json') != manifest
            or read(root / 'selection.json') != read(output / 'selection.json')):
        raise NeedsReview('Selection or manifest changed')
    expected_plan = {'model': full.MODEL, 'index': index, 'count': count, 'partition_policy': full.PARTITION}
    if read(directory / 'worker-plan.json') != expected_plan or full.b.versions() != manifest['software']:
        raise NeedsReview('Worker assignment or experiment2 runtime changed')
    owned = full.workers.owned_identities(cases, manifest, index, count)
    if len(owned) != control['worker_request_counts'][str(index)]:
        raise NeedsReview('Expected request counts changed')
    args = SimpleNamespace(out=root, audio_source='stream', stream_group_mb=256, stream_clip_mb=32)
    if case_keys is not None:
        by_key = {full.b.digest(full.b.request_identity(case, manifest)): case for case in reversed(cases)}
        if len(set(case_keys)) != len(case_keys) or not set(case_keys) <= set(owned):
            raise NeedsReview('Test request selection changed or includes a different worker')
        cases = [by_key[key] for key in case_keys]
    with (directory / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = validated_saved if validated_saved is not None else {}
        if validated_saved is None:
            # Validate existing answers once at startup in the scheduled worker.
            for path in (directory / 'receipts').glob('*.json'):
                receipt = read(path)
                if (path.stem not in owned or receipt.get('request_identity') != owned[path.stem]
                        or receipt.get('status') not in ('ok', 'invalid_output')):
                    raise NeedsReview('Existing answer has a changed identity, status or ownership')
                saved[path.stem] = hashlib.sha256(path.read_bytes()).hexdigest()
        elif not set(saved) <= set(owned):
            raise NeedsReview('Validated answer cache has a different worker assignment')
        runner = RequestRunner(directory, max_calls=max_calls, allow_uncertain=allow_uncertain,
                               carried_extra=carried_extra)
        provider = None
        seen = set()
        for case in cases:
            identity = full.b.request_identity(case, manifest)
            key = full.b.digest(identity)
            if key not in owned or key in seen:
                continue
            seen.add(key)
            if key in saved:
                continue
            if pause_after_calls is not None and runner.calls >= pause_after_calls:
                return 75
            def fetch():
                return (None, None) if case['track'] == 'text_only' else full.b.streamed_audio(case['row'], case['task'], args)
            def call(audio):
                nonlocal provider
                if provider is None:
                    provider = ObservedRealtime(full.b.Hosted(full.MODEL))
                return provider(case['prompt'], audio[0], audio[1], case['task'])
            def parse(receipt):
                return full.b.parse_answer(receipt.get('answer', ''), case['task'],
                                           full.b.options_for(case['row'], case['task'], case['order']))
            def reset_input():
                reader = full.b.STREAM_READER
                full.b.STREAM_READER = None
                if reader is not None:
                    try:
                        reader.close()
                    except Exception:
                        pass  # Discard the failed handle before opening a new ranged read.
            try:
                receipt = runner.run(identity, fetch, call, parse, prior=(prior or {}).get(key), reset_input=reset_input)
            except CallLimit:
                return 75
            if receipt['status'] in ('ok', 'invalid_output'):
                saved[key] = hashlib.sha256((directory / 'receipts' / (key + '.json')).read_bytes()).hexdigest()
            if on_progress is not None:
                on_progress(key, receipt, runner.budget)
        return 0 if len(saved) == len(owned) else 75
