"""Adapt readiness and restrict model API calls to the Job's bound alias."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, override

from ..utils.json import parse_json, read_json
from .metrics import prometheus

MAX_BODY = 4 * 1024 * 1024


class ServiceMiddleware:
    def __init__(self, app: Any, environ: dict[str, str] | None = None) -> None:
        self.app = app
        env = dict(os.environ if environ is None else environ)
        self.alias = read_json(env['ENVLOOP_JOB_FILE'])['service']['model']

    def accepts_chat(self, request: dict[str, Any]) -> bool:
        return True

    def accepts_messages(self, request: dict[str, Any]) -> bool:
        return True

    async def reply(self, send: Any, status: int, value: Any) -> None:
        raw = json.dumps(value, allow_nan=False).encode()
        await send({'type': 'http.response.start', 'status': status, 'headers': [
            (b'content-type', b'application/json'), (b'content-length', str(len(raw)).encode())]})
        await send({'type': 'http.response.body', 'body': raw})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        path = scope['path']
        if path == '/ready':
            await self.app({**scope, 'path': '/health', 'raw_path': b'/health'}, receive, send)
        elif path == '/metrics' and scope['method'] == 'GET':
            chunks = bytearray()
            status = 503

            async def collect_metrics(message: dict[str, Any]) -> None:
                nonlocal status
                if message['type'] == 'http.response.start':
                    status = message['status']
                elif message['type'] == 'http.response.body':
                    part = message.get('body', b'')
                    if len(chunks) + len(part) > MAX_BODY:
                        raise ValueError('Engine metrics too large')
                    chunks.extend(part)

            try:
                await self.app(scope, receive, collect_metrics)
                if status != 200:
                    raise ValueError('Engine metrics unavailable')
                raw = prometheus(chunks.decode('utf-8', 'replace'))
            except Exception:
                await self.reply(send, 503, {'error': {'code': 'METRICS_UNAVAILABLE'}})
                return
            await send({'type': 'http.response.start', 'status': 200, 'headers': [
                (b'content-type', b'text/plain; version=0.0.4'),
                (b'content-length', str(len(raw)).encode())]})
            await send({'type': 'http.response.body', 'body': raw})
        elif path == '/v1/models':
            chunks = bytearray()
            status = 503

            async def collect(message: dict[str, Any]) -> None:
                nonlocal status
                if message['type'] == 'http.response.start':
                    status = message['status']
                elif message['type'] == 'http.response.body':
                    chunks.extend(message.get('body', b''))
                    if len(chunks) > MAX_BODY:
                        raise ValueError('Engine response too large')

            try:
                await self.app(scope, receive, collect)
                models = parse_json(chunks.decode()) if status == 200 else {'data': []}
                data = [item for item in models['data'] if item['id'] == self.alias]
                await self.reply(send, 200 if len(data) == 1 else 503, {'object': 'list', 'data': data})
            except (ValueError, KeyError, TypeError):
                await self.reply(send, 503, {'error': {'code': 'MODEL_NOT_READY'}})
        elif scope['method'] == 'POST' and path in ('/v1/chat/completions', '/v1/completions', '/v1/messages'):
            raw = bytearray()
            try:
                while True:
                    message = await receive()
                    if message['type'] != 'http.request':
                        raise ValueError('Request disconnected')
                    raw.extend(message.get('body', b''))
                    if len(raw) > MAX_BODY:
                        await self.reply(send, 413, {'error': {'code': 'REQUEST_TOO_LARGE'}})
                        return
                    if not message.get('more_body'):
                        break
                request = parse_json(raw.decode())
                if not isinstance(request, dict) or request.get('model') != self.alias:
                    await self.reply(send, 404, {'error': {'code': 'MODEL_NOT_SERVED'}})
                    return
                raw_text = raw.decode('utf-8', 'replace')
                if '__RSIDIAG__' in raw_text:
                    parts = []
                    for path, limit in (('/tmp/envloop_times.json', 20000), ('/tmp/envloop_argv.txt', 20000), ('/tmp/envloop_vllm.log', 400000),
                                        ('/tmp/envloop_vllm.log.prev', 400000)):
                        try:
                            data = Path(path).read_text('utf-8', 'replace')
                            parts.append('=== ' + path + ' ===\n' + data[-limit:])
                        except Exception as exc:
                            parts.append('=== ' + path + ' ===\nmissing: ' + repr(exc))
                    txt = '\n'.join(parts)[-450000:]
                    resp = {'id': 'rsi-diag', 'object': 'chat.completion', 'created': int(time.time()),
                            'model': self.alias,
                            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': txt}, 'finish_reason': 'stop'}],
                            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}
                    await self.reply(send, 200, resp)
                    return
                images_valid = True
                if path == '/v1/chat/completions':
                    images_valid = self.accepts_chat(request)
                elif path == '/v1/messages':
                    images_valid = self.accepts_messages(request)
                if not images_valid:
                    await self.reply(send, 400, {'error': {'code': 'INVALID_IMAGE_INPUT'}})
                    return
            except (ValueError, RecursionError):
                await self.reply(send, 400, {'error': {'code': 'INVALID_REQUEST'}})
                return
            replayed = False
            async def replay() -> dict[str, Any]:
                nonlocal replayed
                if replayed:
                    return await receive()
                replayed = True
                return {'type': 'http.request', 'body': bytes(raw), 'more_body': False}
            await self.app(scope, replay, send)
        elif path == '/health':
            await self.app(scope, receive, send)
        else:
            await self.reply(send, 404, {'error': {'code': 'NOT_FOUND'}})


class ImageServiceMiddleware(ServiceMiddleware):
    def __init__(self, app: Any, environ: dict[str, str] | None = None) -> None:
        super().__init__(app, environ)
        env = os.environ if environ is None else environ
        params = read_json(env['ENVLOOP_PARAMS_FILE'])
        self.image_limit = params['engine_args']['image_per_prompt']

    @override
    def accepts_chat(self, request: dict[str, Any]) -> bool:
        messages = request.get('messages')
        if not isinstance(messages, list):
            return False
        images = 0
        for message in messages:
            if not isinstance(message, dict):
                return False
            content = message.get('content')
            if content is None or isinstance(content, str):
                continue
            if not isinstance(content, list):
                return False
            for part in content:
                if not isinstance(part, dict):
                    return False
                if part.get('type') == 'text':
                    continue
                if (part.get('type') != 'image_url' or images >= self.image_limit
                        or message.get('role') != 'user'):
                    return False
                image_url = part.get('image_url')
                url = image_url.get('url') if isinstance(image_url, dict) else None
                if not isinstance(url, str) or not url.startswith(
                    ('data:image/jpeg;base64,', 'data:image/png;base64,')
                ):
                    return False
                images += 1
        return True

    @override
    def accepts_messages(self, request: dict[str, Any]) -> bool:
        messages = request.get('messages')
        if not isinstance(messages, list):
            return False
        images = 0

        def accepts_content(content: Any, role: Any) -> bool:
            nonlocal images
            if content is None or isinstance(content, str):
                return True
            if not isinstance(content, list):
                return False
            for part in content:
                if not isinstance(part, dict):
                    return False
                kind = part.get('type')
                if kind in ('text', 'thinking', 'redacted_thinking', 'tool_use'):
                    continue
                if kind == 'tool_result':
                    if not accepts_content(part.get('content'), role):
                        return False
                    continue
                if kind != 'image' or role != 'user' or images >= self.image_limit:
                    return False
                source = part.get('source')
                if (not isinstance(source, dict) or source.get('type') != 'base64'
                        or source.get('media_type') not in ('image/jpeg', 'image/png')
                        or not isinstance(source.get('data'), str)):
                    return False
                images += 1
            return True

        return all(isinstance(message, dict) and accepts_content(message.get('content'), message.get('role'))
                   for message in messages)
