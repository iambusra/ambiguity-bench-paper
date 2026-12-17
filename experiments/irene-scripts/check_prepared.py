#!/usr/bin/env python3
"""Verify balanced selection, prepared clips and cached checkpoints before submission."""
import argparse
import os
from pathlib import Path
import sys
import unified_bench as b


def check(names, out, checkpoints=True, audio_source="stream", scope="pilot", tracks=None):
    if not names or len(set(names)) != len(names) or any(n not in b.MODELS for n in names):
        raise ValueError('Choose distinct registered model names')
    tracks = list(b.TRACKS) if tracks is None else list(tracks)
    if not tracks or len(set(tracks)) != len(tracks) or not set(tracks) <= set(b.TRACKS):
        raise ValueError('Choose distinct registered input conditions')
    if 'gpt-audio-1.5' in names and 'text_only' in tracks:
        raise ValueError('GPT-Audio requires audio input for text output; choose --tracks audio_reference audio_only')
    rows, legacy = b.load_data()
    if scope == 'pilot':
        rows, legacy = b.pilot_sample(rows, legacy)
    elif scope != 'full':
        raise ValueError('Unknown scope')
    cases = b.make_cases(rows, legacy, tracks)
    expected = {'protocol': b.PROTOCOL, 'scope': scope, 'audio_source': audio_source, 'tasks': ['interpretation','sarcasm'],
                'tracks': tracks, 'data_revision': b.DATA_REVISION, 'legacy_revision': b.BUSRA_REVISION,
                'data_digest': b.digest({'current': rows, 'legacy': legacy}),
                'recordings': [r['recording_id'] for r in rows],
                'historical_recordings': [r['legacy']['id'] for r in legacy], 'coverage': b.coverage(rows, legacy)}
    if b.read(out/'selection.json') != expected:
        raise ValueError('Preparation selection differs from the requested scope')
    if b.read(out/'prepared.json')['selection_digest'] != b.digest(expected):
        raise ValueError('Preparation did not complete for this selection')
    old = b.OFFLINE
    b.OFFLINE = True
    try:
        for case in cases:
            if audio_source == 'cache' and case['track'] != 'text_only':
                b.prepare_audio(case['row'], case['task'], out/'prepared-audio')
    finally:
        b.OFFLINE = old
    if checkpoints:
        from huggingface_hub import snapshot_download
        for name in names:
            spec = b.MODELS[name]
            if spec['backend'] != 'local':
                continue
            directory = Path(snapshot_download(spec['identity'], revision=spec['revision'], local_files_only=True))
            if not (directory/'config.json').is_file():
                raise ValueError(f'{name}: missing cached config')
            indexes = list(directory.glob('*.safetensors.index.json')) + list(directory.glob('pytorch_model*.index.json'))
            if indexes:
                for index in indexes:
                    for shard in set(b.read(index)['weight_map'].values()):
                        if not (directory/shard).is_file():
                            raise ValueError(f'{name}: missing checkpoint shard {shard}')
            elif not any(directory.glob('*.safetensors')) and not any(directory.glob('pytorch_model*.bin')):
                raise ValueError(f'{name}: checkpoint weights are not cached')
    if any(b.MODELS[n]['backend'] == 'openai' for n in names) and not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('Export OPENAI_API_KEY before submitting GPT-Audio')
    if any(b.MODELS[n]['backend'] == 'vertex' for n in names) and not os.environ.get('GOOGLE_CLOUD_PROJECT'):
        raise ValueError('Set up Vertex ADC and GOOGLE_CLOUD_PROJECT before submitting Gemini')
    print(f'UNIFIED {scope.upper()} INPUTS READY: {len(rows)} interpretation clips, {len(legacy)} historical clips, {len(cases)} trials/model.')
    print(f'Coverage: every category × Contrast/Perception × {len(tracks)} input conditions × both answer orders.')
    print('Audio source:', audio_source, '(HF ranges; no persistent audio cache)' if audio_source == 'stream' else '(legacy disk cache)')
    print('No model classes imported or inference calls made.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--audio-source', choices=['stream','cache'], default='stream')
    parser.add_argument('--scope', choices=['pilot','full'], default='pilot')
    parser.add_argument('--tracks', nargs='+', choices=b.TRACKS, default=list(b.TRACKS))
    args = parser.parse_args()
    check(args.models, args.out, audio_source=args.audio_source, scope=args.scope, tracks=args.tracks)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(f'Input check stopped: {error}', file=sys.stderr)
        sys.exit(1)
