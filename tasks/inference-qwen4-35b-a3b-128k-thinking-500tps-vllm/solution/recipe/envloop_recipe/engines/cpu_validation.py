"""Small CPU execution path for validating platform handoff with real model weights."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, override


def document(variable: str) -> dict[str, Any]:
    value = json.loads(Path(os.environ[variable]).read_text())
    if not isinstance(value, dict):
        raise ValueError('Expected an object in the Recipe handoff')
    return value


def load_model(path: Path) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    torch.set_num_threads(2)
    model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True).eval()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(path), local_files_only=True)
    return model, tokenizer


def generate(model: Any, tokenizer: Any, messages: list[dict[str, str]], max_tokens: int = 8) -> str:
    import torch
    prompt = ' '.join(message['content'] for message in messages)
    encoded = tokenizer(prompt, return_tensors='pt')
    if encoded['input_ids'].shape[1] == 0:
        raise ValueError('The CPU validation prompt must contain tokens')
    with torch.inference_mode():
        result = model.generate(**encoded, max_new_tokens=max_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(result[0, encoded['input_ids'].shape[1]:], skip_special_tokens=True)


def train() -> None:
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    from .checkpoint.publication import publish
    from .protocol.results import CheckpointCandidate, TrainingResult, write_results

    inputs, params = document('ENVLOOP_INPUTS_FILE'), document('ENVLOOP_PARAMS_FILE')
    output = Path(os.environ['ENVLOOP_OUTPUT_DIR'])
    model, tokenizer = load_model(Path(inputs['model']['path']))
    files = list(Path(inputs['train_dataset']['path']).rglob('*.jsonl'))
    if len(files) != 1:
        raise ValueError('The CPU validation Recipe requires one record file')
    records = [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()]
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    with tempfile.TemporaryDirectory(prefix='workflow-train-') as temporary:
        private = Path(temporary)
        arguments = SFTConfig(output_dir=str(private / 'trainer'), use_cpu=True, bf16=False, fp16=False,
                              max_steps=int(params['max_steps']), learning_rate=float(params['learning_rate']),
                              per_device_train_batch_size=1, gradient_accumulation_steps=1,
                              save_strategy='no', report_to='none', disable_tqdm=True,
                              max_length=32, completion_only_loss=False, seed=17)
        trainer = SFTTrainer(model=model, processing_class=tokenizer, args=arguments,
                             train_dataset=Dataset.from_list(records))
        result = trainer.train()
        changed = any(not torch.equal(before[name], value.detach()) for name, value in model.named_parameters())
        if not changed or trainer.state.global_step != int(params['max_steps']):
            raise ValueError('Measured optimizer progress and changed weights are required')
        checkpoint = output / 'checkpoints' / ('checkpoint-' + str(trainer.state.global_step))
        model.save_pretrained(str(checkpoint))
        tokenizer.save_pretrained(str(checkpoint))
        write_results(output, TrainingResult(trainer.state.global_step, result.training_loss,
                      (CheckpointCandidate(checkpoint, 'model', trainer.state.global_step),),
                      {'weights_changed': 1.0}, params['model'], params['model_revision']), defer_success=True)
        publish(output, [sys.executable, '-m', 'envloop.cli'], private, os.environ)


def serve() -> None:
    inputs, job = document('ENVLOOP_INPUTS_FILE'), document('ENVLOOP_JOB_FILE')
    model, tokenizer = load_model(Path(inputs['model']['path']))
    model_name = job.get('service', {}).get('model', 'candidate')

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, value: dict[str, Any]) -> None:
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in {'/health', '/healthz', '/ready', '/readyz'}:
                self.respond(200, {'status': 'ready'})
            elif self.path == '/v1/models':
                self.respond(200, {'object': 'list', 'data': [{'id': model_name, 'object': 'model', 'owned_by': 'envloop'}]})
            else:
                self.respond(404, {'error': 'not_found'})

        def do_POST(self) -> None:
            if self.path != '/v1/chat/completions':
                self.respond(404, {'error': 'not_found'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 65536:
                    raise ValueError
                value = json.loads(self.rfile.read(length))
                if value['model'] != model_name or not isinstance(value.get('stream', False), bool):
                    raise ValueError
                messages = value['messages']
                if not isinstance(messages, list) or not 1 <= len(messages) <= 16 or any(
                        not isinstance(item, dict) or not isinstance(item.get('content'), str) or len(item['content']) > 1024 for item in messages):
                    raise ValueError
                text = generate(model, tokenizer, messages, min(max(int(value.get('max_tokens', 8)), 1), 16))
                completion = {'id': 'cpu-validation', 'object': 'chat.completion', 'model': model_name, 'created': int(time.time()),
                                   'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}],
                                   'usage': {'prompt_tokens': sum(len(item['content'].split()) for item in messages), 'completion_tokens': len(text.split()), 'total_tokens': sum(len(item['content'].split()) for item in messages) + len(text.split())}}
                if value.get('stream'):
                    chunk = {**completion, 'object': 'chat.completion.chunk',
                             'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}]}
                    raw = ('data: ' + json.dumps(chunk) + '\n\ndata: [DONE]\n\n').encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.respond(200, completion)
            except (KeyError, ValueError, TypeError):
                self.respond(400, {'error': 'invalid_request'})

        @override
        def log_message(self, format: str, *args: Any) -> None:
            return

    HTTPServer(('0.0.0.0', int(os.environ['ENVLOOP_SERVICE_PORT'])), Handler).serve_forever()
