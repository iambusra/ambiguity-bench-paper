"""One isolated Realtime response per input; no retries, ASR, or audio cache."""
import base64
import hashlib
import io
import json
import math
import os
import time

MODEL = 'gpt-realtime-2.1'
MAX_OUTPUT_TOKENS = 256
SAMPLE_RATE = 24000


class ContractError(RuntimeError):
    pass


def safe_event(value, key):
    """Keep provider metadata and outputs, omitting credentials and audio bytes."""
    if isinstance(value, dict):
        return {name:('[redacted]' if name.lower() in ('client_secret','authorization','api_key','access_token')
                      else '[audio omitted]' if name == 'audio' and isinstance(item, str)
                      else safe_event(item, key)) for name,item in value.items()}
    if isinstance(value, list):
        return [safe_event(item, key) for item in value]
    if isinstance(value, str):
        return value.replace(key, '[redacted]')
    return value


def session_config():
    # An empty string left the provider's default voice instructions in place
    # in the first live pilot. Set an explicit, task-neutral instruction.
    return {'type': 'realtime', 'output_modalities': ['text'],
            'instructions': 'Follow the task instructions in the user message.',
            'max_output_tokens': MAX_OUTPUT_TOKENS, 'reasoning': {'effort': 'minimal'},
            'tools': [], 'tool_choice': 'none',
            'audio': {'input': {'format': {'type': 'audio/pcm', 'rate': SAMPLE_RATE},
                                'turn_detection': None, 'transcription': None,
                                'noise_reduction': None}}}


def generation_config():
    return {'session': session_config(), 'conversation': 'none',
            'fresh_connection_per_request': True,
            'audio_preprocessing': 'decode-downmix-resample24k-pcm16le-v1',
            'max_audio_seconds': 120, 'automatic_retry': False,
            'temperature': 'not supported by Realtime GA; provider default'}


def pcm_audio(data):
    """Convert only the selected clip in memory, retaining its transport hash."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    if not data or len(data) > 32*1024**2:
        raise ValueError('Encoded audio exceeds bounds')
    info = sf.info(io.BytesIO(data))
    if (not 0 < info.samplerate <= 192000 or not 0 < info.channels <= 8 or
            not 0 < info.frames <= info.samplerate*120 or
            info.frames*info.channels*4 > 64*1024**2):
        raise ValueError('Decoded audio exceeds bounds')
    wave, rate = sf.read(io.BytesIO(data), dtype='float32', always_2d=True)
    wave = wave.mean(axis=1)
    if not np.isfinite(wave).all():
        raise ValueError('Nonfinite audio')
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE//divisor, rate//divisor)
    pcm = np.rint(np.clip(wave, -1, 32767/32768)*32768).astype('<i2').tobytes()
    return pcm, {'format': 'pcm_s16le', 'sample_rate': SAMPLE_RATE, 'channels': 1,
                 'samples': len(pcm)//2, 'seconds': len(pcm)/2/SAMPLE_RATE,
                 'sha256': hashlib.sha256(pcm).hexdigest(),
                 'encoded_sha256': hashlib.sha256(data).hexdigest()}


def usage_cost(usage):
    """Conservative listed-price cost, including reasoning; no caching discount."""
    detail = usage['input_token_details']
    audio, text = detail['audio_tokens'], detail['text_tokens']
    output = usage['output_tokens']
    if any(type(v) is not int or v < 0 for v in (audio, text, output, usage['input_tokens'])):
        raise ContractError('Invalid provider usage')
    if audio+text != usage['input_tokens']:
        raise ContractError('Unaccounted input modality')
    if usage['output_token_details'].get('audio_tokens', 0) != 0:
        raise ContractError('Unexpected audio output')
    return (32*audio+4*text+24*output)/1_000_000


def validate_session(session):
    expected = session_config()
    for key in ('output_modalities', 'max_output_tokens', 'reasoning', 'instructions', 'tool_choice', 'tools'):
        if session.get(key) != expected[key]:
            raise ContractError('Server did not apply session setting: '+key)
    if session.get('model') != MODEL:
        raise ContractError('Unexpected provider model')
    actual = session.get('audio', {}).get('input', {})
    for key, value in expected['audio']['input'].items():
        if actual.get(key) != value:
            raise ContractError('Server did not apply input audio setting: '+key)


class Realtime:
    def __init__(self, name=MODEL):
        if name != MODEL:
            raise ValueError('This pilot is fixed to '+MODEL)
        self.key = os.environ['OPENAI_API_KEY']

    def __call__(self, prompt, audio_path, mime, task):
        import websocket
        content = [{'type': 'input_text', 'text': prompt}]
        transport = None
        if audio_path is not None:
            pcm, transport = pcm_audio(audio_path.read_bytes())
            content.append({'type': 'input_audio', 'audio': base64.b64encode(pcm).decode('ascii')})
        connection = None
        raw = {'session_created': None, 'session_updated': None, 'response_done': None}
        response_sent = False
        phase = 'connect'
        deadline = time.monotonic()+180

        def send(event):
            connection.send(json.dumps(event, separators=(',', ':')))

        def receive(wanted):
            for _ in range(256):
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Realtime response deadline')
                connection.settimeout(min(30, remaining))
                payload = connection.recv()
                if not payload or len(payload) > 1024**2:
                    raise ContractError('Closed connection or oversized server event')
                event = json.loads(payload)
                kind = event.get('type', '')
                if kind == 'error':
                    # A server error can echo a large audio input. Retain diagnostic
                    # code/type/message/param, never a raw input payload or headers.
                    error = event.get('error', {})
                    raw['error'] = safe_event({k:error[k] for k in ('type','code','message','param') if k in error}, self.key)
                    if len(str(raw['error'])) > 4096:
                        raw['error'] = safe_event({k:error[k] for k in ('type','code','param') if k in error}, self.key)
                    raise ContractError('Provider error; inspect saved receipt')
                if kind.startswith('response.output_audio') or kind.startswith('conversation.item.input_audio_transcription'):
                    raise ContractError('Unexpected generated audio or input transcription')
                if kind == wanted:
                    return safe_event(event, self.key)
                if kind == 'response.done':
                    raw['response_done'] = safe_event(event, self.key)
                    raise ContractError('Unexpected response before explicit request')
            raise ContractError('Too many events without expected acknowledgement')

        try:
            connection = websocket.create_connection(
                'wss://api.openai.com/v1/realtime?model='+MODEL,
                header=['Authorization: Bearer '+self.key], timeout=30, suppress_origin=True)
            raw['session_created'] = receive('session.created')
            phase = 'configure'
            send({'type': 'session.update', 'session': session_config()})
            raw['session_updated'] = receive('session.updated')
            validate_session(raw['session_updated']['session'])
            phase = 'response'
            # Explicit input and conversation=none exclude any accumulated history.
            # No VAD or buffer commit can start additional billable responses.
            response_sent = True  # A send failure can still leave transmission uncertain.
            send({'type': 'response.create', 'response': {
                'conversation': 'none', 'output_modalities': ['text'],
                'max_output_tokens': MAX_OUTPUT_TOKENS,
                'input': [{'type': 'message', 'role': 'user', 'content': content}]}})
            raw['response_done'] = receive('response.done')
            response = raw['response_done']['response']
            usage = response['usage']
            cost = usage_cost(usage)
            if (usage['output_tokens'] > MAX_OUTPUT_TOKENS or
                    bool(usage['input_token_details']['audio_tokens']) != (transport is not None)):
                raise ContractError('Output cap or input modality mismatch')
            parts = []
            for item in response.get('output', []):
                if item.get('type') == 'reasoning':
                    continue
                if item.get('type') != 'message' or item.get('role') != 'assistant':
                    raise ContractError('Unexpected tool or output item')
                for part in item.get('content', []):
                    if part.get('type') != 'output_text':
                        raise ContractError('Unexpected output modality or refusal')
                    parts.append(part['text'])
            return {'answer': ''.join(parts), 'finished': response['status'] == 'completed',
                    'model_version': raw['session_updated']['session']['model'],
                    'http_status': 200, 'http_status_origin': 'compatibility value; WebSocket response',
                    'p_a': None, 'score_note': 'Token-score metric unavailable for this adapter.',
                    'transport_audio': transport, 'raw': raw,
                    'listed_price_uncached_usd': cost, 'request_outcome': response['status']}
        except Exception as error:
            # Never save exception text: WebSocket exceptions may contain headers.
            code = getattr(error, 'status_code', None)
            return {'answer': '', 'finished': False, 'p_a': None,
                    'model_version': (raw.get('session_updated') or {}).get('session', {}).get('model'),
                    'http_status': code if code in (400,401,403,404,429) else 400,
                    'http_status_origin': 'handshake' if code else 'synthetic stop signal for WebSocket error',
                    'error_type': type(error).__name__, 'error_phase': phase,
                    'validation_error': str(error) if isinstance(error, ContractError) else None,
                    'request_outcome': 'uncertain' if response_sent else 'not_started',
                    'transport_audio': transport, 'raw': raw}
        finally:
            if connection is not None:
                try:
                    connection.close()
                except Exception:
                    pass
